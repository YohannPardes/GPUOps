"""The LLM provider. LLM_PROVIDER picks one implementation; everything else only sees a LangChain chat model."""

from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel


class LlmProvider(ABC):
    """A source of chat models. Implementations: OpenAICompatProvider, OllamaProvider, MeteredLlm."""

    @abstractmethod
    def chat_model(self) -> BaseChatModel:
        """A chat model ready for tool calling and structured output."""
