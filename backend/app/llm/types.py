from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class LLMTask(str, Enum):
    summarization = "summarization"
    rag = "rag"


@dataclass
class ProviderAttempt:
    provider: str
    model: str
    success: bool
    error_kind: Optional[str] = None
    message: Optional[str] = None
    http_status: Optional[int] = None
    prompt_chars: int = 0
    latency_ms: Optional[float] = None


@dataclass
class ChatResult:
    text: str
    provider: str
    model: str
    attempts: list[ProviderAttempt] = field(default_factory=list)

    @property
    def model_used(self) -> str:
        return f"{self.provider}/{self.model}"


def attempts_to_dict(attempts: list[ProviderAttempt]) -> list[dict]:
    return [
        {
            "provider": a.provider,
            "model": a.model,
            "success": a.success,
            "error_kind": a.error_kind,
            "message": (a.message or "")[:200] if a.message else None,
            "http_status": a.http_status,
            "prompt_chars": a.prompt_chars,
            "latency_ms": a.latency_ms,
        }
        for a in attempts
    ]
