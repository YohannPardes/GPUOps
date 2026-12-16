"""A local model served by Ollama, e.g. on the GPU workstation over the LAN."""

from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama

from gpuops.llm.base import LlmProvider


class OllamaProvider(LlmProvider):
    def __init__(self, base_url: str, model: str, temperature: float = 0) -> None:
        self._base_url = base_url
        self._model = model
        self._temperature = temperature

    def chat_model(self) -> BaseChatModel:
        return ChatOllama(base_url=self._base_url, model=self._model, temperature=self._temperature)
