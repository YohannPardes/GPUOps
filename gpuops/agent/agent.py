"""The agent's four abilities. It recommends; the backend checks its claims and decides what may happen."""

import json
import re
from uuid import uuid4

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from gpuops.agent import prompts
from gpuops.agent.brief import TELEMETRY, brief
from gpuops.agent.grounding import ground
from gpuops.agent.loop import AgentUnavailable, ToolLoop, Trace, ask_structured
from gpuops.agent.tools import Backend, action_tools, read_tools
from gpuops.domain.agent import AgentLimits
from gpuops.domain.incidents import Answer, Correction, Finding, IncidentReport, Lesson, LessonDraft
from gpuops.domain.jobs import Job, JobSpec
from gpuops.domain.monitoring import Anomaly, RuleDraft, Severity
from gpuops.llm.base import LlmProvider
from gpuops.llm.metering import MeteredLlm, TokenLedger

__all__ = ["Agent", "AgentUnavailable", "DraftRefused"]  # AgentUnavailable is raised from the loop too


GUESSES = ["hidden"]  # words of a guess no tool showed; a lesson that uses one is refused


class DraftRefused(Exception):
    """The model's draft doesn't validate. Nothing is saved or submitted."""


class QuestionOutcome(BaseModel):
    """The structured output asked of the model for a question."""

    answer: Answer
    incident: Finding | None = None  # only when the model found a real problem


class Agent:
    """Investigates, answers questions and drafts rules and jobs. Its conclusions are grounded and its actions are
    only proposals."""

    def __init__(
        self, llm: LlmProvider, backend: Backend, limits: AgentLimits, ledger: TokenLedger | None = None
    ) -> None:
        """`ledger` is the daily cap `llm` is already metered on, shared with the other modules' LLM calls. Without
        one, the agent keeps its own and meters `llm` on it."""
        self._clock = backend.clock  # one clock for the agent and its tools
        if ledger is None:
            ledger = TokenLedger(limits.daily_tokens, self._clock)
            llm = MeteredLlm(llm, ledger)
        self._llm = llm
        self._backend = backend
        self._limits = limits
        self._ledger = ledger
        self._loop = ToolLoop(llm, ledger, self._clock, limits.stall_after_calls)

    def investigate(self, about: Anomaly | Job) -> IncidentReport:
        """Investigate an anomaly or a failed job within the budget for its severity. Always returns a grounded
        report with a backend id, even when the model concludes nothing (then: insufficient evidence).
        AgentUnavailable if the LLM provider fails."""
        incident_id = _new_incident_id()
        severity: Severity = about.severity if isinstance(about, Anomaly) else "critical"  # a failed job lost its run
        trace = Trace(tools_called={prompts.TRIGGER})  # the backend gave the trigger: it can be cited
        finding = None
        if not self._ledger.exhausted():
            kind = "anomaly" if isinstance(about, Anomaly) else "failed job"
            # it starts where the one-call diagnosis would end: the telemetry summary and the knowledge hits
            start = brief(self._backend, about)
            trace.tools_called.add(TELEMETRY)
            trace.docs_retrieved.update(h.chunk.metadata.doc_id for h in start.hits)
            messages: list[BaseMessage] = [
                SystemMessage(prompts.INVESTIGATE),
                HumanMessage(f"Investigate this {kind}: {about.model_dump_json()}\n\n{start.text()}"),
            ]
            tools = read_tools(self._backend, trace) + action_tools(self._backend, trace, incident_id)
            finding = self._loop.run(messages, tools, self._limits.incident[severity], Finding, trace)
        if finding is None:
            finding = _unknown_finding(about, severity)
        elif finding.node_id is None:  # left unplaced: it is where the trigger happened
            finding = finding.model_copy(update=dict(zip(("node_id", "gpu_index"), _place(about), strict=True)))
        return ground(self._file(finding, incident_id), trace)

    def answer(self, question: str, node_id: str | None = None) -> tuple[Answer, IncidentReport | None]:
        """A grounded Answer, plus a grounded IncidentReport when the model established a real problem;
        related_incident_id then points to it. Questions only get read tools. AgentUnavailable if the LLM
        provider fails."""
        trace = Trace()
        outcome = None
        if not self._ledger.exhausted():
            asked = question if node_id is None else f"{question} (about node {node_id})"
            messages: list[BaseMessage] = [SystemMessage(prompts.ANSWER), HumanMessage(asked)]
            tools = read_tools(self._backend, trace)
            outcome = self._loop.run(messages, tools, self._limits.question, QuestionOutcome, trace)
        if outcome is None:
            return ground(_NO_ANSWER, trace), None
        incident = ground(self._file(outcome.incident, _new_incident_id()), trace) if outcome.incident else None
        if incident and incident.insufficient_evidence:  # filed only if the evidence really supports it
            incident = None
        answer = ground(outcome.answer, trace)
        return answer.model_copy(update={"related_incident_id": incident and incident.incident_id}), incident

    def draft_rule(self, text: str) -> RuleDraft:
        """One structured call. DraftRefused if it doesn't validate; AgentUnavailable past the daily cap or if the
        LLM provider fails."""
        return self._draft(RuleDraft, prompts.DRAFT_RULE, text)

    def draft_job(self, text: str) -> JobSpec:
        """One structured call. DraftRefused if it doesn't validate; AgentUnavailable past the daily cap or if the
        LLM provider fails."""
        return self._draft(JobSpec, prompts.DRAFT_JOB, text)

    def learn(self, report: IncidentReport, correction: Correction) -> Lesson:
        """The model looks at the data again with the read tools, within the drafting budget, and writes a lesson
        about the report it got wrong. DraftRefused if it gives no valid lesson; AgentUnavailable past the daily cap
        or if the LLM provider fails."""
        if self._ledger.exhausted():
            raise AgentUnavailable("the daily LLM token cap is reached")
        names = sorted(n.id for n in self._backend.nodes.list())  # a lesson must hold on any machine
        told = {
            "your_report": report.model_dump(mode="json"),
            "what_was_true": correction.model_dump(),
            "names_you_must_not_write": names,
        }
        messages: list[BaseMessage] = [SystemMessage(prompts.LEARN), HumanMessage(json.dumps(told))]
        trace = Trace()
        draft = self._loop.run(messages, read_tools(self._backend, trace), self._limits.drafting, LessonDraft, trace)
        if draft is None:
            raise DraftRefused("the model gave no valid lesson")
        written = draft.model_dump_json().lower()
        if banned := [w for w in [*names, *GUESSES] if re.search(rf"\b{re.escape(w.lower())}\b", written)]:
            raise DraftRefused(f"the lesson names {', '.join(banned)}")
        # what was concluded and what was true are facts the backend has: the model doesn't restate them
        concluded = f"{report.category}: {report.probable_root_cause or 'no cause given'}"
        actually = f"{correction.category}: {correction.note}" if correction.note else correction.category
        return Lesson(**draft.model_dump(), concluded=concluded, actually=actually)

    def _draft[D: BaseModel](self, schema: type[D], instructions: str, text: str) -> D:
        if self._ledger.exhausted():
            raise AgentUnavailable("the daily LLM token cap is reached")
        draft = ask_structured(
            self._llm, schema, [SystemMessage(instructions), HumanMessage(text)], self._limits.drafting.timeout_s
        )
        if draft is None:
            raise DraftRefused(f"the model gave no valid {schema.__name__}")
        return draft

    def _file(self, finding: Finding, incident_id: str) -> IncidentReport:
        """The finding with what the backend decides: its id and when it was filed."""
        return IncidentReport(**finding.model_dump(), incident_id=incident_id, created_at=self._clock())


_NO_ANSWER = Answer(
    answer="I couldn't establish an answer from the fleet's data.",
    evidence=[],
    knowledge_sources=[],
    confidence="low",
    insufficient_evidence=True,
)


def _new_incident_id() -> str:
    return f"INC-{uuid4().hex[:8]}"


def _place(about: Anomaly | Job) -> tuple[str | None, int | None]:
    """The node and GPU the trigger is about."""
    if isinstance(about, Anomaly):
        return about.node_id, about.gpu_index
    placement = about.placement
    if placement is None:
        return None, None
    return placement.node_id, placement.gpu_indices[0] if placement.gpu_indices else None


def _unknown_finding(about: Anomaly | Job, severity: Severity) -> Finding:
    """What the backend knows by itself, for when the model concludes nothing."""
    node_id, gpu_index = _place(about)
    if isinstance(about, Anomaly):
        symptom = about.message
    else:
        symptom = f"job {about.spec.name} {about.status} with exit code {about.exit_code}"
    return Finding(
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
