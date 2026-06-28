import asyncio
from typing import Optional

from groq import Groq
from loguru import logger

from app.config import settings


class LLMService:

    def __init__(self):
        self._client: Optional[Groq] = None

    def get_client(self) -> Groq:
        if self._client is None:
            if not settings.groq_api_key:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Add it to your .env file."
                )
            self._client = Groq(api_key=settings.groq_api_key)
            logger.info("Groq client initialized")
        return self._client

    @property
    def configured(self) -> bool:
        return bool(settings.groq_api_key)

    def _chat_sync(
        self,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        client = self.get_client()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()

    async def chat(
        self,
        system: str,
        user: str,
        model: str,
        max_tokens: int = None,
        temperature: float = None,
    ) -> str:
        max_tokens = max_tokens or settings.groq_max_tokens
        temperature = temperature if temperature is not None else settings.groq_temperature
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._chat_sync(system, user, model, max_tokens, temperature),
        )

    def _ping_sync(self) -> bool:
        client = self.get_client()
        client.chat.completions.create(
            model=settings.groq_rag_model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
        )
        return True

    async def ping(self) -> bool:
        if not self.configured:
            return False
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._ping_sync)


llm_service = LLMService()
