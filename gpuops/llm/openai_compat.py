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
        max_output_tokens: int = 4096,
    ) -> None:
        # one model, so one HTTP client whose connections are reused; a request never waits past timeout_s
        self._timeout_s = timeout_s
        self._model = ChatOpenAI(
            model=model,
            api_key=SecretStr(api_key),
            base_url=base_url,
            temperature=temperature,
            timeout=timeout_s,
            max_retries=max_retries,
            max_tokens=max_output_tokens,
        )

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        if timeout_s is None or timeout_s >= self._timeout_s:
            return self._model
        # a copy whose client has the shorter timeout; with_options keeps the same connection pool
        root = self._model.root_client.with_options(timeout=timeout_s)
        return self._model.model_copy(
            update={"root_client": root, "client": root.chat.completions, "request_timeout": timeout_s}
        )
