"""Logs every call of a provider's chat model: which LLM answered, how long it took, or why it failed."""

import logging
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from gpuops.llm.base import LlmProvider

log = logging.getLogger("gpuops.llm")


class LoggedLlm(LlmProvider):
    """Wraps a provider so that each call (plain, with tools, or structured) logs one line on the "gpuops.llm"
    logger: INFO with the time taken and tokens when it answers, WARNING with the error when it fails.
    `name` says which LLM it is in those lines, e.g. "claude-code sonnet"."""

    def __init__(self, name: str, provider: LlmProvider) -> None:
        self.provider = provider
        self._log = _CallLog(name)
        self._model = self._logged(provider.chat_model())

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        return self._model if timeout_s is None else self._logged(self.provider.chat_model(timeout_s))

    def _logged(self, model: BaseChatModel) -> BaseChatModel:
        callbacks = model.callbacks if isinstance(model.callbacks, list) else []
        # a copy, so the provider's own (cached) model is left unchanged
        return model.model_copy(update={"callbacks": [*callbacks, self._log]})


class _CallLog(BaseCallbackHandler):
    def __init__(self, name: str) -> None:
        self._name = name
        self._started: dict[UUID, float] = {}

    def on_chat_model_start(self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._started[run_id] = time.monotonic()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        tokens = sum(
            g.message.usage_metadata["total_tokens"]
            for gs in response.generations
            for g in gs
            if isinstance(g, ChatGeneration) and isinstance(g.message, AIMessage) and g.message.usage_metadata
        )
        log.info("LLM %s answered in %.1f s, %d tokens", self._name, self._elapsed(run_id), tokens)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        error_text = f"{type(error).__name__}: {error}"[:300]
        log.warning("LLM %s failed after %.1f s: %s", self._name, self._elapsed(run_id), error_text)

    def _elapsed(self, run_id: UUID) -> float:
        return time.monotonic() - self._started.pop(run_id, time.monotonic())
