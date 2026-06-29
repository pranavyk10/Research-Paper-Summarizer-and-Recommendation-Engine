from google import genai
from google.genai import types

from app.config import settings
from app.llm.errors import classify_error
from app.llm.types import LLMTask


class GeminiProvider:
    name = "gemini"

    def __init__(self):
        self._client: genai.Client | None = None

    @property
    def configured(self) -> bool:
        return bool(settings.gemini_api_key)

    def get_client(self) -> genai.Client:
        if self._client is None:
            if not settings.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set.")
            self._client = genai.Client(api_key=settings.gemini_api_key)
        return self._client

    def get_model(self, task: LLMTask) -> str:
        if task == LLMTask.summarization:
            return settings.gemini_summarization_model
        return settings.gemini_rag_model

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
            config = types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                system_instruction=system or None,
            )
            response = client.models.generate_content(
                model=model,
                contents=user,
                config=config,
            )
            text = response.text
            if not text:
                raise RuntimeError("Gemini returned empty response")
            return text.strip()
        except Exception as exc:
            raise classify_error(exc, self.name, model) from exc

    def ping_sync(self) -> bool:
        client = self.get_client()
        response = client.models.generate_content(
            model=settings.gemini_rag_model,
            contents="ping",
            config=types.GenerateContentConfig(max_output_tokens=5),
        )
        return bool(response.text)
