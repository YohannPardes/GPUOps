"""Claude through the Anthropic API."""

from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import SecretStr

from gpuops.llm.base import LlmProvider

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicProvider(LlmProvider):
    """Claude chat models. Structured output uses the API's JSON schema mode, since current models refuse forced
    tool calls; a refused request is retried on another model by the API's server-side fallbacks."""

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, timeout_s: float = 120, max_retries: int = 1) -> None:
        # one model, so one HTTP client whose connections are reused; a request never waits past timeout_s
        self._model = _Claude(
            model=model,
            api_key=SecretStr(api_key),
            default_request_timeout=timeout_s,
            max_retries=max_retries,
            max_tokens=16_000,
            betas=["server-side-fallback-2026-07-01"],
            model_kwargs={"fallbacks": "default"},  # the API picks the fallback model by refusal category
        )

    def chat_model(self) -> BaseChatModel:
        return self._model


class _Claude(ChatAnthropic):
    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[Any, Any]:
        return super().with_structured_output(schema, include_raw=include_raw, method="json_schema", **kwargs)
