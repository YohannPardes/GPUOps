"""The LLM provider. Everything else only sees a LangChain chat model."""

from abc import ABC, abstractmethod

from langchain_core.language_models import BaseChatModel


class LlmProvider(ABC):
    """A source of chat models. Implementations: AnthropicProvider, OpenAICompatProvider, OllamaProvider,
    FallbackLlm (several in order) and MeteredLlm (counts tokens)."""

    @abstractmethod
    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        """A chat model ready for tool calling and structured output. With timeout_s, none of its requests waits
        longer than that, nor longer than the provider's own timeout; None: the provider's own timeout."""
