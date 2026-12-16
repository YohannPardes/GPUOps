"""The agent's four abilities. It recommends; the backend checks its claims and decides what may happen."""

from collections.abc import Callable
from datetime import datetime

from pydantic import BaseModel

from gpuops.agent.loop import TokenLedger
from gpuops.agent.tools import Backend
from gpuops.domain.agent import AgentLimits
from gpuops.domain.incidents import Answer, IncidentReport
from gpuops.domain.jobs import Job, JobSpec
from gpuops.domain.monitoring import Anomaly, RuleDraft
from gpuops.llm.base import LlmProvider


class DraftRefused(Exception):
    """The model's draft doesn't validate. Nothing is saved or submitted."""


class AgentUnavailable(Exception):
    """The daily token cap is reached: only deterministic work continues until tomorrow."""


class QuestionOutcome(BaseModel):
    """The structured output asked of the model for a question."""

    answer: Answer
    incident: IncidentReport | None = None  # only when the model found a real problem


class Agent:
    def __init__(
        self,
        llm: LlmProvider,
        backend: Backend,
        limits: AgentLimits,
        clock: Callable[[], datetime],
        ledger: TokenLedger | None = None,
    ) -> None:
        self._llm = llm
        self._backend = backend
        self._limits = limits
        self._clock = clock
        self._ledger = ledger or TokenLedger(limits.daily_tokens, clock)

    def investigate(self, about: Anomaly | Job) -> IncidentReport:
        """Investigate an anomaly or a failed job within the budget for its severity. Always returns a grounded
        report with a backend id, even when the model concludes nothing (then: insufficient evidence)."""
        raise NotImplementedError

    def answer(self, question: str, node_id: str | None = None) -> tuple[Answer, IncidentReport | None]:
        """A grounded Answer, plus a grounded IncidentReport when the model established a real problem;
        related_incident_id then points to it."""
        raise NotImplementedError

    def draft_rule(self, text: str) -> RuleDraft:
        """One structured call. Raises DraftRefused if it doesn't validate, AgentUnavailable past the daily cap."""
        raise NotImplementedError

    def draft_job(self, text: str) -> JobSpec:
        """One structured call. Raises DraftRefused if it doesn't validate, AgentUnavailable past the daily cap."""
        raise NotImplementedError
