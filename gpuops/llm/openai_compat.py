"""A hosted model behind an OpenAI-compatible chat API (OpenAI, OpenRouter, Groq, vLLM...)."""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from gpuops.llm.base import LlmProvider


class OpenAICompatProvider(LlmProvider):
    """Chat models from any OpenAI-compatible API."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,  # None: OpenAI itself
        temperature: float = 0,
        timeout_s: float = 60,
        max_retries: int = 1,
    ) -> None:
        # one model, so one HTTP client whose connections are reused; a request never waits past timeout_s
        self._model = ChatOpenAI(
            model=model,
            api_key=SecretStr(api_key),
            base_url=base_url,
            temperature=temperature,
            timeout=timeout_s,
            max_retries=max_retries,
        )

    def chat_model(self) -> BaseChatModel:
        return self._model
