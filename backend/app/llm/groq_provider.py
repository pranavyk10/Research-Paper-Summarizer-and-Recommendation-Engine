from groq import Groq

from app.config import settings
from app.llm.errors import classify_error
from app.llm.types import LLMTask


class GroqProvider:
    name = "groq"

    def __init__(self):
        self._client: Groq | None = None

    @property
    def configured(self) -> bool:
        return bool(settings.groq_api_key)

    def get_client(self) -> Groq:
        if self._client is None:
            if not settings.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not set.")
            self._client = Groq(api_key=settings.groq_api_key)
        return self._client

    def get_model(self, task: LLMTask) -> str:
        if task == LLMTask.summarization:
            return settings.groq_summarization_model
        return settings.groq_rag_model

    def chat_sync(
        self,
        system: str,
        user: str,
        task: LLMTask,
        max_tokens: int,
        temperature: float,
        model_override: str | None = None,
    ) -> str:
        model = model_override or self.get_model(task)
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
            model=settings.groq_rag_model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=5,
        )
        return True
