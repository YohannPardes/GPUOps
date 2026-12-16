"""Fakes for the parts that would otherwise need a network, a model or a GPU."""

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ValidationError

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.domain.decisions import Decision, Question
from gpuops.domain.monitoring import MonitoringRule
from gpuops.domain.notifications import Notification
from gpuops.domain.telemetry import GpuPoint, SystemPoint, TelemetryBatch
from gpuops.knowledge.embedder import Embedder
from gpuops.llm.base import LlmProvider
from gpuops.notify.base import NotificationFailed, Notifier
from gpuops.storage.base import MetricsStore, RuleStore


class FakeClock:
    def __init__(self, start: datetime = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class RecordingNotifier(Notifier):
    def __init__(self) -> None:
        self.sent: list[Notification] = []

    def notify(self, notification: Notification) -> None:
        self.sent.append(notification)


class FailingNotifier(Notifier):
    """A channel that is down."""

    def notify(self, notification: Notification) -> None:
        raise NotificationFailed("channel down")


class InMemoryRuleStore(RuleStore):
    def __init__(self) -> None:
        self._rules: dict[str, MonitoringRule] = {}

    def save(self, rule: MonitoringRule) -> None:
        self._rules[rule.id] = rule

    def delete(self, rule_id: str) -> None:
        self._rules.pop(rule_id, None)

    def list(self) -> list[MonitoringRule]:
        return list(self._rules.values())


class InMemoryMetricsStore(MetricsStore):
    """Raw batches only; the bucketed history isn't needed by the modules that use this fake."""

    def __init__(self) -> None:
        self._batches: list[TelemetryBatch] = []

    def insert(self, batch: TelemetryBatch) -> None:
        self._batches.append(batch)
        self._batches.sort(key=lambda b: b.collected_at)

    def latest(self, node_id: str) -> TelemetryBatch | None:
        return next((b for b in reversed(self._batches) if b.node_id == node_id), None)

    def recent(self, node_id: str, since: datetime) -> list[TelemetryBatch]:
        return [b for b in self._batches if b.node_id == node_id and b.collected_at >= since]

    def gpu_history(
        self, node_id: str, gpu_index: int, since: datetime, until: datetime, step_s: int
    ) -> list[GpuPoint]:
        raise NotImplementedError

    def system_history(self, node_id: str, since: datetime, until: datetime, step_s: int) -> list[SystemPoint]:
        raise NotImplementedError

    def prune(self, before: datetime) -> int:
        kept = [b for b in self._batches if b.collected_at >= before]
        pruned, self._batches = len(self._batches) - len(kept), kept
        return pruned


class _Counter:
    def __init__(self) -> None:
        self.value = 0


class _ContractChatModel(BaseChatModel):
    """Knows nothing about prompts, tool names or call order: it only follows the chat model contract.

    - Structured output: answers with the first canned answer that validates against the requested schema
      (keys the schema doesn't have are dropped), or raises like a model that can't produce one.
    - Free text with tools bound: either stops at once, or keeps asking for a tool forever.
    """

    answers: list[dict[str, Any]]
    keeps_calling_tools: bool
    counter: _Counter
    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "contract-fake"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kw: Any
    ) -> ChatResult:
        self.counter.value += 1
        if self.keeps_calling_tools and self.tool_names:
            message = AIMessage(content="", tool_calls=[{"name": self.tool_names[0], "args": {}, "id": "call"}])
        else:
            message = AIMessage(content="I can't tell.")
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_ContractChatModel":
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.model_copy(update={"tool_names": names})

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        def answer(_: Any) -> BaseModel:
            self.counter.value += 1
            if not self.answers:
                raise ValueError("the model gave no structured answer")
            error: ValidationError | None = None
            for payload in self.answers:
                try:
                    fields = {k: v for k, v in payload.items() if k in schema.model_fields}
                    return cast(BaseModel, schema.model_validate(fields))
                except ValidationError as e:
                    error = e
            raise error  # type: ignore[misc]

        return RunnableLambda(answer)


class FakeLlm(LlmProvider):
    """An LLM for contract tests. `answers` are what it says when asked for structured output.
    With keeps_calling_tools it never concludes, to exercise the agent's budget. `calls` counts every call."""

    def __init__(self, answers: list[dict[str, Any]] | None = None, keeps_calling_tools: bool = False) -> None:
        self._counter = _Counter()
        self._model = _ContractChatModel(
            answers=answers or [], keeps_calling_tools=keeps_calling_tools, counter=self._counter
        )

    @property
    def calls(self) -> int:
        return self._counter.value

    def chat_model(self) -> BaseChatModel:
        return self._model


class HashEmbedder(Embedder):
    """Deterministic bag-of-words vectors: texts that share words end up close."""

    size = 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            v = [0.0] * self.size
            for word in text.lower().split():
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.size] += 1.0
            vectors.append(v)
        return vectors


class UnavailableDecisions(DecisionModel):
    """A decision model that is always down, so every decision takes its safe default (usually: ask the agent).
    System tests use it to stay independent of which decisions are delegated."""

    def decide(self, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        raise DecisionUnavailable("no decision model in tests")
