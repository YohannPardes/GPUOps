"""The LLM provider. Everything else only sees a LangChain chat model."""

from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel


class LlmProvider(ABC):
    """A source of chat models. Implementations: AnthropicProvider, OpenAICompatProvider, OllamaProvider,
    FallbackLlm (several in order) and MeteredLlm (counts tokens)."""

    @abstractmethod
    def chat_model(self) -> BaseChatModel:
        """A chat model ready for tool calling and structured output."""
