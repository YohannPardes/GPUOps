"""The daily token cap, counted where every module's LLM calls pass: the provider. The agent's runs, its drafts and
conclusions, and the decision model's LLM fallback all spend from the same ledger."""

import threading
from collections.abc import Callable
from datetime import datetime
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from gpuops.llm.base import LlmProvider


class TokenLedger:
    """Tokens spent today, across every LLM call. It starts again at midnight UTC of the injected clock.
    Thread-safe: API requests and the background loop spend from it at the same time."""

    def __init__(self, daily_tokens: int, clock: Callable[[], datetime]) -> None:
        self.daily_tokens = daily_tokens
        self._clock = clock
        self._lock = threading.Lock()
        self._day = clock().date()
        self._spent = 0

    def spend(self, tokens: int) -> None:
        with self._lock:
            self._roll_over()
            self._spent += tokens

    def exhausted(self) -> bool:
        return self.remaining() == 0

    def remaining(self) -> int:
        """Tokens left today, never below 0."""
        with self._lock:
            self._roll_over()
            return max(0, self.daily_tokens - self._spent)

    def _roll_over(self) -> None:
        if (today := self._clock().date()) != self._day:
            self._day, self._spent = today, 0


class MeteredLlm(LlmProvider):
    """Wraps a provider so that every call of its chat model (plain, with tools, or structured) spends the tokens
    the provider reports on the ledger."""

    def __init__(self, inner: LlmProvider, ledger: TokenLedger) -> None:
        self._inner = inner
        self._meter = _Meter(ledger)

    def chat_model(self, timeout_s: float | None = None) -> BaseChatModel:
        model = self._inner.chat_model(timeout_s)
        callbacks = model.callbacks if isinstance(model.callbacks, list) else []
        # A copy, so the inner provider's model (which it may cache) isn't changed.
        return model.model_copy(update={"callbacks": [*callbacks, self._meter]})


class _Meter(BaseCallbackHandler):
    """Spends the usage of every finished chat model call."""

    def __init__(self, ledger: TokenLedger) -> None:
        self._ledger = ledger

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for g in generations:
                if isinstance(g, ChatGeneration) and isinstance(g.message, AIMessage) and g.message.usage_metadata:
                    self._ledger.spend(g.message.usage_metadata["total_tokens"])
