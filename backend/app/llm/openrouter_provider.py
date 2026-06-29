from openai import OpenAI

from app.config import settings
from app.llm.errors import classify_error
from app.llm.types import LLMTask


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self):
        self._client: OpenAI | None = None

    @property
    def configured(self) -> bool:
        return bool(settings.openrouter_api_key)

    def get_client(self) -> OpenAI:
        if self._client is None:
            if not settings.openrouter_api_key:
                raise RuntimeError("OPENROUTER_API_KEY is not set.")
            self._client = OpenAI(
                api_key=settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
            )
        return self._client

    def get_model(self, task: LLMTask) -> str:
        if task == LLMTask.summarization:
            return settings.openrouter_summarization_model
        return settings.openrouter_rag_model

    def chat_sync(
        self,
        system: str,
        user: str,
        task: LLMTask,
        max_tokens: int,
        temperature: float,
    ) -> str:
        model = self.get_model(task)
        try:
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
        except Exception as exc:
            raise classify_error(exc, self.name, model) from exc

    def ping_sync(self) -> bool:
        client = self.get_client()
        client.chat.completions.create(
            model=settings.openrouter_rag_model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
        )
        return True
