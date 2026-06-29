from typing import Protocol

from app.llm.types import LLMTask


class LLMProvider(Protocol):
    name: str

    @property
    def configured(self) -> bool: ...

    def get_model(self, task: LLMTask) -> str: ...

    def chat_sync(
        self,
        system: str,
        user: str,
        task: LLMTask,
        max_tokens: int,
        temperature: float,
    ) -> str: ...

    def ping_sync(self) -> bool: ...
