import asyncio
import time
from typing import Optional

from loguru import logger

from app.config import settings
from app.llm.errors import (
    AllProvidersFailedError,
    LLMCallError,
    LLMErrorKind,
    parse_rate_limit_cooldown_sec,
)
from app.llm.gemini_provider import GeminiProvider
from app.llm.groq_provider import GroqProvider
from app.llm.openrouter_provider import OpenRouterProvider
from app.llm.types import ChatResult, LLMTask, ProviderAttempt, attempts_to_dict


class LLMService:

    def __init__(self):
        self._providers = {
            "groq": GroqProvider(),
            "gemini": GeminiProvider(),
            "openrouter": OpenRouterProvider(),
        }
        self._disabled: set[str] = set()
        self._cooldown_until: dict[str, float] = {}
        self._last_error_kind: dict[str, str] = {}

    @property
    def configured(self) -> bool:
        return any(p.configured for p in self._providers.values())

    def get_provider_order(self) -> list[str]:
        order = [
            name.strip().lower()
            for name in settings.llm_provider_order.split(",")
            if name.strip()
        ]
        return [name for name in order if name in self._providers]

    def _is_on_cooldown(self, provider_name: str) -> bool:
        until = self._cooldown_until.get(provider_name, 0)
        return time.time() < until

    def _set_rate_limit_cooldown(self, provider_name: str, exc: Exception) -> None:
        seconds = parse_rate_limit_cooldown_sec(
            exc, settings.llm_rate_limit_cooldown_sec
        )
        self._cooldown_until[provider_name] = time.time() + seconds
        logger.warning(
            f"LLM cooldown {provider_name} for {seconds}s (rate limit)"
        )

    def get_provider_status(self) -> dict:
        now = time.time()
        status = {}
        for name, provider in self._providers.items():
            cooldown_until = self._cooldown_until.get(name)
            status[name] = {
                "configured": provider.configured,
                "disabled": name in self._disabled,
                "on_cooldown": self._is_on_cooldown(name),
                "cooldown_until": cooldown_until if cooldown_until and cooldown_until > now else None,
                "last_error_kind": self._last_error_kind.get(name),
                "summarization_model": provider.get_model(LLMTask.summarization)
                if provider.configured
                else None,
                "rag_model": provider.get_model(LLMTask.rag) if provider.configured else None,
            }
        return status

    def _record_attempt(
        self,
        attempts: list[ProviderAttempt],
        provider_name: str,
        model: str,
        prompt_chars: int,
        t0: float,
        success: bool,
        error_kind: str | None = None,
        message: str | None = None,
        http_status: int | None = None,
    ) -> ProviderAttempt:
        latency_ms = (time.perf_counter() - t0) * 1000
        attempt = ProviderAttempt(
            provider=provider_name,
            model=model,
            success=success,
            error_kind=error_kind,
            message=(message or "")[:300] if message else None,
            http_status=http_status,
            prompt_chars=prompt_chars,
            latency_ms=round(latency_ms, 1),
        )
        attempts.append(attempt)
        return attempt

    def _call_provider(
        self,
        provider_name: str,
        system: str,
        user: str,
        task: LLMTask,
        max_tokens: int,
        temperature: float,
        model_override: str | None = None,
    ) -> tuple[str, str]:
        provider = self._providers[provider_name]
        if provider_name == "groq" and model_override:
            text = provider.chat_sync(
                system, user, task, max_tokens, temperature,
                model_override=model_override,
            )
            return text, model_override
        model = model_override or provider.get_model(task)
        text = provider.chat_sync(system, user, task, max_tokens, temperature)
        return text, model

    def _chat_sync(
        self,
        system: str,
        user: str,
        task: LLMTask,
        max_tokens: int,
        temperature: float,
    ) -> ChatResult:
        prompt_chars = len(system or "") + len(user or "")
        attempts: list[ProviderAttempt] = []
        order = self.get_provider_order()

        for provider_name in order:
            if provider_name in self._disabled:
                logger.debug(f"LLM skip {provider_name}: disabled (auth error)")
                continue

            if self._is_on_cooldown(provider_name):
                logger.debug(f"LLM skip {provider_name}: rate-limit cooldown")
                continue

            provider = self._providers[provider_name]
            if not provider.configured:
                logger.debug(f"LLM skip {provider_name}: not configured")
                continue

            models_to_try: list[str | None] = [None]
            if provider_name == "groq" and task == LLMTask.summarization:
                rag_model = settings.groq_rag_model
                if rag_model != provider.get_model(task):
                    models_to_try.append(rag_model)

            for model_override in models_to_try:
                model = model_override or provider.get_model(task)
                t0 = time.perf_counter()
                try:
                    text, model_used = self._call_provider(
                        provider_name,
                        system,
                        user,
                        task,
                        max_tokens,
                        temperature,
                        model_override=model_override,
                    )
                    self._record_attempt(
                        attempts, provider_name, model_used, prompt_chars, t0, True
                    )
                    logger.info(
                        f"LLM OK | provider={provider_name} | model={model_used} | "
                        f"task={task.value} | attempts={len(attempts)} | "
                        f"prompt_chars={prompt_chars}"
                    )
                    return ChatResult(
                        text=text,
                        provider=provider_name,
                        model=model_used,
                        attempts=attempts,
                    )
                except LLMCallError as exc:
                    self._record_attempt(
                        attempts,
                        provider_name,
                        model,
                        prompt_chars,
                        t0,
                        False,
                        exc.kind.value,
                        str(exc),
                        exc.http_status,
                    )
                    self._last_error_kind[provider_name] = exc.kind.value
                    logger.warning(
                        f"LLM FAIL | provider={provider_name} | model={model} | "
                        f"error={exc.kind.value} | http={exc.http_status} | "
                        f"prompt_chars={prompt_chars} | msg={str(exc)[:200]}"
                    )
                    if exc.skip_provider:
                        self._disabled.add(provider_name)
                        logger.warning(
                            f"LLM disabled {provider_name} for session (auth error)"
                        )
                        break
                    if exc.kind == LLMErrorKind.rate_limit:
                        self._set_rate_limit_cooldown(provider_name, exc)
                        break
                    if (
                        exc.kind == LLMErrorKind.context_too_large
                        and provider_name == "groq"
                        and model_override is None
                        and len(models_to_try) > 1
                    ):
                        logger.info(
                            f"LLM retry groq with smaller model {settings.groq_rag_model}"
                        )
                        continue
                    break
                except Exception as exc:
                    self._record_attempt(
                        attempts,
                        provider_name,
                        model,
                        prompt_chars,
                        t0,
                        False,
                        LLMErrorKind.unknown.value,
                        str(exc),
                    )
                    self._last_error_kind[provider_name] = LLMErrorKind.unknown.value
                    logger.warning(
                        f"LLM FAIL | provider={provider_name} | model={model} | "
                        f"error=unknown | msg={str(exc)[:200]}"
                    )
                    break

        raise AllProvidersFailedError(attempts)

    async def chat(
        self,
        system: str,
        user: str,
        task: LLMTask,
        max_tokens: int = None,
        temperature: float = None,
    ) -> ChatResult:
        max_tokens = max_tokens or settings.groq_max_tokens
        temperature = (
            temperature if temperature is not None else settings.groq_temperature
        )
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._chat_sync(system, user, task, max_tokens, temperature),
        )

    def _ping_provider_sync(self, provider_name: str) -> bool:
        provider = self._providers.get(provider_name)
        if not provider or not provider.configured:
            return False
        provider.ping_sync()
        return True

    async def ping_all(self) -> dict[str, bool]:
        results = {}
        for name in self._providers:
            if not self._providers[name].configured:
                results[name] = False
                continue
            try:
                loop = asyncio.get_event_loop()
                ok = await loop.run_in_executor(
                    None, lambda n=name: self._ping_provider_sync(n)
                )
                results[name] = ok
            except Exception as exc:
                logger.warning(f"LLM ping failed for {name}: {exc}")
                results[name] = False
        return results

    async def ping(self) -> bool:
        results = await self.ping_all()
        return any(results.values())

    def get_client(self):
        """Backward compat for code that checks Groq client."""
        groq = self._providers["groq"]
        return groq.get_client() if groq.configured else None

    @staticmethod
    def serialize_attempts(attempts: list[ProviderAttempt]) -> list[dict]:
        return attempts_to_dict(attempts)


llm_service = LLMService()
