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
from gpuops.domain.actions import ActionProposal
from gpuops.domain.decisions import Decision, Question
from gpuops.domain.incidents import Anomaly, IncidentReport, Notification
from gpuops.knowledge.embedder import Embedder
from gpuops.llm.base import LlmProvider
from gpuops.notify.base import Notifier


class FakeClock:
    def __init__(self, start: datetime = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class RecordingNotifier(Notifier):
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.alerts: list[Anomaly] = []
        self.reports: list[IncidentReport] = []
        self.approvals: list[ActionProposal] = []
        self.notifications: list[Notification] = []

    def send(self, text: str) -> None:
        self.texts.append(text)

    def alert(self, anomaly: Anomaly) -> None:
        self.alerts.append(anomaly)

    def report(self, report: IncidentReport) -> None:
        self.reports.append(report)

    def ask_approval(self, proposal: ActionProposal) -> None:
        self.approvals.append(proposal)

    def notify(self, notification: Notification) -> None:
        self.notifications.append(notification)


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
