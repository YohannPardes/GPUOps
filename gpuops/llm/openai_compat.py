"""A hosted model behind an OpenAI-compatible chat API (OpenAI, OpenRouter, Groq, vLLM...)."""

from langchain_core.language_models import BaseChatModel

from gpuops.llm.base import LlmProvider


class OpenAICompatProvider(LlmProvider):
    def __init__(self, model: str, api_key: str, base_url: str | None = None, temperature: float = 0) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url  # None: OpenAI itself
        self._temperature = temperature

    def chat_model(self) -> BaseChatModel:
        raise NotImplementedError
