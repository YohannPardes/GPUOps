"""The agent's four abilities. It recommends; the backend checks its claims and decides what may happen."""

from collections.abc import Callable
from datetime import datetime
from typing import cast, get_args
from uuid import uuid4

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from gpuops.agent import prompts
from gpuops.agent.grounding import ground
from gpuops.agent.loop import TokenLedger, ToolLoop, Trace
from gpuops.agent.tools import Backend, make_tools
from gpuops.domain.actions import ActionKind
from gpuops.domain.agent import AgentLimits
from gpuops.domain.incidents import Answer, IncidentReport
from gpuops.domain.jobs import Job, JobSpec
from gpuops.domain.monitoring import Anomaly, RuleDraft, Severity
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
        self._loop = ToolLoop(llm, self._ledger, clock, limits.stall_after_calls)

    def investigate(self, about: Anomaly | Job) -> IncidentReport:
        """Investigate an anomaly or a failed job within the budget for its severity. Always returns a grounded
        report with a backend id, even when the model concludes nothing (then: insufficient evidence)."""
        incident_id = _new_incident_id()
        severity: Severity = about.severity if isinstance(about, Anomaly) else "critical"  # a failed job lost its run
        trace = Trace()
        report = None
        if not self._ledger.exhausted():
            kind = "anomaly" if isinstance(about, Anomaly) else "failed job"
            messages: list[BaseMessage] = [
                SystemMessage(prompts.INVESTIGATE),
                HumanMessage(f"Investigate this {kind}: {about.model_dump_json()}"),
            ]
            tools = make_tools(self._backend, trace, incident_id)
            report = self._loop.run(messages, tools, self._limits.incident[severity], IncidentReport, trace)
        report = ground(report or _unknown_report(about, severity), trace)
        return report.model_copy(update={"incident_id": incident_id, "created_at": self._clock()})

    def answer(self, question: str, node_id: str | None = None) -> tuple[Answer, IncidentReport | None]:
        """A grounded Answer, plus a grounded IncidentReport when the model established a real problem;
        related_incident_id then points to it."""
        trace = Trace()
        outcome = None
        if not self._ledger.exhausted():
            asked = question if node_id is None else f"{question} (about node {node_id})"
            messages: list[BaseMessage] = [SystemMessage(prompts.ANSWER), HumanMessage(asked)]
            read_only = [t for t in make_tools(self._backend, trace) if t.name not in get_args(ActionKind)]
            outcome = self._loop.run(messages, read_only, self._limits.question, QuestionOutcome, trace)
        if outcome is None:
            return ground(_NO_ANSWER, trace), None
        incident = ground(outcome.incident, trace) if outcome.incident else None
        if incident and not incident.insufficient_evidence:  # filed only if the evidence really supports it
            incident = incident.model_copy(update={"incident_id": _new_incident_id(), "created_at": self._clock()})
        else:
            incident = None
        answer = ground(outcome.answer, trace)
        return answer.model_copy(update={"related_incident_id": incident and incident.incident_id}), incident

    def draft_rule(self, text: str) -> RuleDraft:
        """One structured call. Raises DraftRefused if it doesn't validate, AgentUnavailable past the daily cap."""
        return self._draft(RuleDraft, prompts.DRAFT_RULE, text)

    def draft_job(self, text: str) -> JobSpec:
        """One structured call. Raises DraftRefused if it doesn't validate, AgentUnavailable past the daily cap."""
        return self._draft(JobSpec, prompts.DRAFT_JOB, text)

    def _draft[D: BaseModel](self, schema: type[D], instructions: str, text: str) -> D:
        if self._ledger.exhausted():
            raise AgentUnavailable("the daily LLM token cap is reached")
        model = self._llm.chat_model().with_structured_output(schema)
        try:
            return cast(D, model.invoke([SystemMessage(instructions), HumanMessage(text)]))
        except (ValidationError, OutputParserException) as e:
            raise DraftRefused(str(e)) from e


_NO_ANSWER = Answer(
    answer="I couldn't establish an answer from the fleet's data.",
    evidence=[],
    knowledge_sources=[],
    confidence="low",
    insufficient_evidence=True,
)


def _new_incident_id() -> str:
    return f"INC-{uuid4().hex[:8]}"


def _unknown_report(about: Anomaly | Job, severity: Severity) -> IncidentReport:
    """What the backend knows by itself, for when the model concludes nothing."""
    node_id: str | None
    if isinstance(about, Anomaly):
        node_id, gpu_index, symptom = about.node_id, about.gpu_index, about.message
    else:
        placement = about.placement
        node_id = placement.node_id if placement else None
        gpu_index = placement.gpu_indices[0] if placement and placement.gpu_indices else None
        symptom = f"job {about.spec.name} {about.status} with exit code {about.exit_code}"
    return IncidentReport(
        incident_id="",  # set by the caller
        node_id=node_id,
        gpu_index=gpu_index,
        category="unknown",
        severity=severity,
        symptoms=[symptom],
        hypotheses=[],
        probable_root_cause=None,
        evidence=[],
        knowledge_sources=[],
        confidence="low",
        insufficient_evidence=True,
    )
