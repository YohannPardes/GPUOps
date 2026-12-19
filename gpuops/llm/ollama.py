"""A local model served by Ollama, e.g. on the GPU workstation over the LAN."""

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from gpuops.llm.base import LlmProvider


class OllamaProvider(LlmProvider):
    """Chat models from an Ollama server."""

    def __init__(
        self, base_url: str, model: str, temperature: float = 0, timeout_s: float = 120, keep_alive: str = "30m"
    ) -> None:
        # one model, so one HTTP client whose connections are reused. keep_alive keeps the model loaded between
        # investigations; timeout_s bounds each request (it includes loading the model after a quiet spell).
        self._timeout_s = timeout_s
        self._settings = {"base_url": base_url, "model": model, "temperature": temperature, "keep_alive": keep_alive}
        self._model = self._build(timeout_s)

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        if timeout_s is None or timeout_s >= self._timeout_s:
            return self._model
        return self._build(timeout_s)  # the Ollama client takes its timeout only when it is made

    def _build(self, timeout_s: float) -> ChatOllama:
        return ChatOllama(**self._settings, client_kwargs={"timeout": timeout_s})
