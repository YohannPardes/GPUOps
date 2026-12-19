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

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 120,
        max_retries: int = 1,
        max_output_tokens: int = 4096,
    ) -> None:
        # one model, so one HTTP client whose connections are reused; a request never waits past timeout_s
        self._settings: dict[str, Any] = {
            "model": model,
            "api_key": SecretStr(api_key),
            "max_retries": max_retries,
            "max_tokens": max_output_tokens,
            "betas": ["server-side-fallback-2026-07-01"],
            "model_kwargs": {"fallbacks": "default"},  # the API picks the fallback model by refusal category
        }
        self._timeout_s = timeout_s
        self._model = self._build(timeout_s)

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        if timeout_s is None or timeout_s >= self._timeout_s:
            return self._model
        return self._build(timeout_s)  # a copy would keep the shared model's cached client and its timeout

    def _build(self, timeout_s: float) -> "_Claude":
        return _Claude(**self._settings, default_request_timeout=timeout_s)


class _Claude(ChatAnthropic):
    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[Any, Any]:
        return super().with_structured_output(schema, include_raw=include_raw, method="json_schema", **kwargs)
