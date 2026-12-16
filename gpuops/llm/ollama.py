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
        self._model = ChatOllama(
            base_url=base_url,
            model=model,
            temperature=temperature,
            keep_alive=keep_alive,
            client_kwargs={"timeout": timeout_s},
        )

    def chat_model(self) -> BaseChatModel:
        return self._model
