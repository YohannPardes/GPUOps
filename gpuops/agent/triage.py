"""Small typed decisions around the agent's investigations, each asked of the decision chain for its need:
triage and dedup ("fast"), failure classification ("cheap") and the grounding check ("quality"). When a chain
can't answer, or answers below the configured confidence, the safe default wins: investigate, and keep the report."""

from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from typing import Any

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.domain.decisions import Choice, Decision, Question, Screening, TriageConfig, YesNo
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.jobs import Job
from gpuops.domain.monitoring import Anomaly
from gpuops.storage.base import IncidentStore


class Triage:
    def __init__(
        self,
        decisions: Mapping[str, DecisionModel],
        incidents: IncidentStore,
        clock: Callable[[], datetime],
        config: TriageConfig,
    ) -> None:
        """decisions: the chains of build_system, by need; "fast", "cheap" and "quality" are used."""
        self._decisions = decisions
        self._incidents = incidents
        self._clock = clock
        self._config = config

    def screen(self, about: Anomaly | Job) -> Screening:
        """Not worth investigating: a confident repeat of a recent incident on the same node, a non-critical
        anomaly confidently judged not to need it, or a job that confidently failed on its own bug."""
        state: dict[str, Any] = about.model_dump(mode="json")
        node_id = about.node_id if isinstance(about, Anomaly) else about.placement.node_id if about.placement else None
        fast: dict[str, Question] = {}
        if recent := self._recent(node_id):
            options = {"new": "a new problem, unlike all of these"}
            options |= {r.incident_id: f"{r.incident_id}: {r.category}: {_summary(r)}" for r in recent}
            same = "Is this the same problem as one of these recent ones?"
            if isinstance(about, Job):  # two jobs may well fail on the same error for different reasons
                same = "Is this the same job failing again for the same reason as in one of these recent incidents?"
            fast["repeat"] = Choice(instructions=same, options=options)
        if isinstance(about, Anomaly) and about.severity != "critical":  # a critical one is always investigated
            fast["worth_it"] = YesNo(instructions="Does this anomaly need investigating, rather than being expected?")
        answers = self._ask("fast", state, fast)
        if (repeat := answers.get("repeat")) and repeat.value != "new":
            return Screening(investigate=False, reason=f"a repeat of {repeat.value}", duplicate_of=str(repeat.value))
        if (worth := answers.get("worth_it")) and worth.value is False:
            return Screening(investigate=False, reason="judged not to need an investigation")
        if isinstance(about, Anomaly):
            return Screening(investigate=True)
        why = Choice(instructions="Why did this job fail?", options=FAILURES)
        cause = self._ask("cheap", state, {"failure": why}).get("failure")
        if cause is None:
            return Screening(investigate=True)
        if cause.value == "job_bug":
            return Screening(investigate=False, reason=FAILURES["job_bug"], failure="job_bug")
        return Screening(investigate=True, failure=str(cause.value))

    def check(self, report: IncidentReport) -> IncidentReport:
        """The report marked insufficient evidence (confidence low) when its evidence confidently doesn't support
        its probable root cause; otherwise unchanged."""
        if report.insufficient_evidence or not report.probable_root_cause:
            return report
        state = report.model_dump(mode="json", include={"symptoms", "evidence", "probable_root_cause"})
        supported = YesNo(instructions="Does the evidence support the probable root cause?", default=True)
        answer = self._ask("quality", state, {"supported": supported}).get("supported")
        if answer is None or answer.value is not False:
            return report
        return report.model_copy(update={"insufficient_evidence": True, "confidence": "low"})

    def _ask(self, need: str, state: dict[str, Any], questions: dict[str, Question]) -> dict[str, Decision]:
        """The confident answers only: one below min_confidence, or a chain that can't answer, gives none."""
        if not questions or need not in self._decisions:
            return {}
        try:
            answers = self._decisions[need].decide(state, questions)
        except DecisionUnavailable:
            return {}
        return {k: d for k, d in answers.items() if d.confidence >= self._config.min_confidence}

    def _recent(self, node_id: str | None) -> list[IncidentReport]:
        if node_id is None:
            return []
        # An incident whose cause was never established is no answer to a new problem.
        since = self._clock() - timedelta(minutes=self._config.dedup_window_minutes)
        return [r for r in self._incidents.list(since) if r.node_id == node_id and not r.insufficient_evidence]


FAILURES = {
    "job_bug": "a bug or bad input in the job's own code",
    "out_of_memory": "the job ran out of GPU memory",
    "driver": "a GPU driver or CUDA problem",
    "hardware": "a GPU or node fault",
    "interrupted": "killed or stopped from outside the job",
    "unknown": "none of these is clear",
}


def _summary(report: IncidentReport) -> str:
    return report.probable_root_cause or "; ".join(report.symptoms)
