"""Fakes for the parts that would otherwise need a network, a model or a GPU."""

import hashlib
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from gpuops.domain.actions import ActionProposal
from gpuops.domain.incidents import Anomaly, IncidentReport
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

    def send(self, text: str) -> None:
        self.texts.append(text)

    def alert(self, anomaly: Anomaly) -> None:
        self.alerts.append(anomaly)

    def report(self, report: IncidentReport) -> None:
        self.reports.append(report)

    def ask_approval(self, proposal: ActionProposal) -> None:
        self.approvals.append(proposal)


def tool_call(tool: str, /, **args: Any) -> AIMessage:
    """An AI message asking for one tool call. Structured output is a tool call named after the schema."""
    return AIMessage(content="", tool_calls=[{"name": tool, "args": args, "id": f"call-{tool}"}])


class _ScriptedChatModel(GenericFakeChatModel):
    """Replays the scripted messages in order, whatever the prompt, and accepts any tools."""

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_ScriptedChatModel":  # type: ignore[override]
        return self


class ScriptedLlm(LlmProvider):
    """An LLM that answers with a fixed script. `calls` counts the answers given."""

    def __init__(self, script: list[AIMessage]) -> None:
        self.script = list(script)
        self.calls = 0

    def chat_model(self) -> BaseChatModel:
        def replay() -> Any:
            for message in self.script:
                self.calls += 1
                yield message
            raise AssertionError("the LLM was called more often than the script allows")

        return _ScriptedChatModel(messages=replay())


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
