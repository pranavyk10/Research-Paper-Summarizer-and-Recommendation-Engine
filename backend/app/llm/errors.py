import re
from enum import Enum
from typing import Optional


class LLMErrorKind(str, Enum):
    context_too_large = "context_too_large"
    rate_limit = "rate_limit"
    auth_error = "auth_error"
    timeout = "timeout"
    server_error = "server_error"
    unknown = "unknown"


class LLMCallError(Exception):
    """Raised when a single provider call fails with a classified error."""

    def __init__(
        self,
        kind: LLMErrorKind,
        message: str,
        provider: str = "",
        model: str = "",
        http_status: Optional[int] = None,
        retryable: bool = True,
    ):
        self.kind = kind
        self.provider = provider
        self.model = model
        self.http_status = http_status
        self.retryable = retryable
        super().__init__(message)

    @property
    def skip_provider(self) -> bool:
        return self.kind == LLMErrorKind.auth_error


class AllProvidersFailedError(Exception):
    """Raised when every provider in the fallback chain fails."""

    def __init__(self, attempts: list):
        self.attempts = attempts
        msgs = "; ".join(
            f"{a.provider}/{a.model}: {a.error_kind} — {(a.message or '')[:120]}"
            for a in attempts
        )
        super().__init__(f"All LLM providers failed: {msgs}")


def is_rate_limit_error(exc: Exception) -> bool:
    if isinstance(exc, LLMCallError):
        return exc.kind == LLMErrorKind.rate_limit
    msg = str(exc).lower()
    exc_type = type(exc).__name__.lower()
    if "rate_limit_exceeded" in msg or "rate limit" in msg or "rate_limit" in msg:
        return True
    if "tokens per minute" in msg or " tpm" in msg or msg.endswith("tpm"):
        return True
    if "quota" in msg or "resourceexhausted" in exc_type or "ratelimit" in exc_type:
        return True
    status = _extract_http_status(exc)
    return status == 429


def is_context_too_large(exc: Exception) -> bool:
    if isinstance(exc, LLMCallError):
        return exc.kind == LLMErrorKind.context_too_large
    if is_rate_limit_error(exc):
        return False
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "context length",
            "context_length",
            "too many tokens",
            "maximum context",
            "max context",
            "input is too long",
            "payload too large",
        )
    ) or (
        "too large" in msg
        and "tokens per minute" not in msg
        and "rate_limit_exceeded" not in msg
    )


def should_shrink_context(exc: Exception) -> bool:
    if is_context_too_large(exc):
        return True
    if isinstance(exc, AllProvidersFailedError):
        return any(
            a.error_kind == LLMErrorKind.context_too_large.value
            for a in exc.attempts
        )
    return False


def should_fallback_provider(exc: Exception) -> bool:
    if isinstance(exc, LLMCallError):
        return exc.kind in (
            LLMErrorKind.rate_limit,
            LLMErrorKind.auth_error,
            LLMErrorKind.server_error,
            LLMErrorKind.timeout,
        )
    if isinstance(exc, AllProvidersFailedError):
        return True
    return is_rate_limit_error(exc)


def parse_rate_limit_cooldown_sec(exc: Exception, default: int = 60) -> int:
    msg = str(exc)
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if match:
        return max(1, int(float(match.group(1))))
    match = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+)", msg, re.IGNORECASE)
    if match:
        return max(1, int(match.group(1)))
    return default


def _extract_http_status(exc: Exception) -> Optional[int]:
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        if response is not None:
            status_code = getattr(response, "status_code", None)
    if status_code is not None:
        return int(status_code)
    return None


def classify_error(
    exc: Exception,
    provider: str = "",
    model: str = "",
) -> LLMCallError:
    if isinstance(exc, LLMCallError):
        return exc

    msg = str(exc).lower()
    exc_type = type(exc).__name__.lower()
    http_status = _extract_http_status(exc)

    if http_status in (401, 403) or "authentication" in msg or "api key" in msg or "invalid api" in msg:
        return LLMCallError(
            LLMErrorKind.auth_error,
            str(exc),
            provider,
            model,
            http_status,
            retryable=False,
        )

    if is_rate_limit_error(exc):
        return LLMCallError(
            LLMErrorKind.rate_limit,
            str(exc),
            provider,
            model,
            http_status,
        )

    if is_context_too_large(exc):
        return LLMCallError(
            LLMErrorKind.context_too_large,
            str(exc),
            provider,
            model,
            http_status,
        )

    if (
        http_status is not None and http_status >= 500
        or "internal server" in msg
        or "service unavailable" in msg
        or "502" in msg
        or "503" in msg
    ):
        return LLMCallError(
            LLMErrorKind.server_error,
            str(exc),
            provider,
            model,
            http_status,
        )

    if (
        "timeout" in msg
        or "timed out" in msg
        or "connection" in msg
        or "connect" in msg
    ):
        return LLMCallError(
            LLMErrorKind.timeout,
            str(exc),
            provider,
            model,
            http_status,
        )

    return LLMCallError(
        LLMErrorKind.unknown,
        str(exc),
        provider,
        model,
        http_status,
    )
