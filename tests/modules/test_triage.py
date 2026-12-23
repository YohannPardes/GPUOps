"""The Triage contract: which anomalies and failed jobs are worth the agent, and which reports keep their cause.
Each need's chain is a ScriptedDecisions; a chain that can't answer, or isn't sure enough, leaves the safe default."""

from datetime import UTC, datetime, timedelta

from gpuops.agent.triage import Triage
from gpuops.decisions.base import DecisionModel
from gpuops.domain.decisions import TriageConfig
from gpuops.domain.incidents import Evidence, IncidentReport
from gpuops.domain.jobs import Job, JobSpec, Placement
from gpuops.domain.monitoring import Anomaly, Severity
from tests.fakes import FakeClock, InMemoryIncidentStore, ScriptedDecisions

NOW = datetime(2026, 12, 19, 18, 0, tzinfo=UTC)
CONFIG = TriageConfig(min_confidence=0.8, dedup_window_minutes=60)


def anomaly(severity: Severity = "warning", node_id: str = "workstation") -> Anomaly:
    return Anomaly(
        rule_id="gpu-hot", node_id=node_id, gpu_index=0, severity=severity, started_at=NOW, message="GPU 0 at 91 C"
    )


FAILED = Job(
    id="job-1",
    spec=JobSpec(name="training", command=["python", "train.py"], estimated_vram_gb=18),
    status="failed",
    placement=Placement(decision="run", node_id="workstation", gpu_indices=[0], reason="fits"),
    submitted_at=NOW - timedelta(hours=1),
    exit_code=1,
    log_tail=["KeyError: 'labels'"],
)


def report(
    incident_id: str = "INC-1", node_id: str = "workstation", age: timedelta = timedelta(minutes=10)
) -> IncidentReport:
    return IncidentReport(
        incident_id=incident_id,
        node_id=node_id,
        category="thermal_throttling",
        severity="warning",
        symptoms=["GPU 0 at 91 C"],
        hypotheses=["fan curve too flat"],
        probable_root_cause="the fan curve is too flat for this load",
        evidence=[Evidence(source="get_gpu_metrics", observation="91 C for 10 min")],
        knowledge_sources=[],
        confidence="high",
        insufficient_evidence=False,
        created_at=NOW - age,
    )


def triage(*past: IncidentReport, **chains: DecisionModel) -> Triage:
    store = InMemoryIncidentStore()
    for r in past:
        store.save(r)
    return Triage(chains, store, FakeClock(NOW), CONFIG)


# --- dedup ---


def test_a_confident_repeat_of_a_recent_incident_on_the_same_node_is_not_investigated() -> None:
    screening = triage(report(), fast=ScriptedDecisions(choose="INC-1")).screen(anomaly())

    assert not screening.investigate
    assert screening.duplicate_of == "INC-1"


def test_incidents_elsewhere_or_long_ago_are_not_offered_as_repeats() -> None:
    elsewhere, old = report("INC-2", node_id="laptop"), report("INC-3", age=timedelta(hours=3))
    fast = ScriptedDecisions(choose="INC")

    screening = triage(elsewhere, old, fast=fast).screen(anomaly())

    assert screening.investigate
    assert screening.duplicate_of is None


def test_an_unsure_repeat_is_still_investigated() -> None:
    screening = triage(report(), fast=ScriptedDecisions(choose="INC-1", confidence=0.5)).screen(anomaly())

    assert screening.investigate


def test_a_failure_is_no_repeat_of_an_incident_whose_cause_was_never_established() -> None:
    vague = report().model_copy(update={"insufficient_evidence": True})

    assert triage(vague, fast=ScriptedDecisions(choose="INC-1")).screen(FAILED).investigate


def test_the_repeat_question_tells_another_job_apart_from_the_same_one() -> None:
    fast = ScriptedDecisions(choose="new")
    triage(report(), fast=fast).screen(FAILED)

    assert "same job" in fast.asked[0]["repeat"].instructions


# --- triage ---


def test_a_warning_judged_not_worth_it_is_not_investigated() -> None:
    assert not triage(fast=ScriptedDecisions(yes_no=False)).screen(anomaly("warning")).investigate


def test_a_critical_anomaly_is_always_investigated() -> None:
    assert triage(fast=ScriptedDecisions(yes_no=False)).screen(anomaly("critical")).investigate


# --- failure classification ---


def test_a_job_that_failed_on_its_own_bug_is_not_investigated() -> None:
    screening = triage(fast=ScriptedDecisions(), cheap=ScriptedDecisions(choose="bug")).screen(FAILED)

    assert not screening.investigate
    assert screening.failure is not None
    assert screening.reason


def test_a_job_that_ran_out_of_gpu_memory_is_investigated_with_its_cause() -> None:
    screening = triage(fast=ScriptedDecisions(), cheap=ScriptedDecisions(choose="memory")).screen(FAILED)

    assert screening.investigate
    assert screening.failure is not None


# --- safe defaults ---


def test_when_no_chain_can_answer_everything_is_investigated() -> None:
    down = ScriptedDecisions(down=True)
    t = triage(report(), fast=down, cheap=down)

    assert t.screen(anomaly()).investigate
    assert t.screen(FAILED).investigate


# --- grounding check ---


def test_a_cause_the_evidence_does_not_support_becomes_insufficient_evidence() -> None:
    checked = triage(quality=ScriptedDecisions(yes_no=False)).check(report())

    assert checked.insufficient_evidence
    assert checked.confidence == "low"


def test_a_supported_cause_or_an_unsure_check_keeps_the_report() -> None:
    assert triage(quality=ScriptedDecisions(yes_no=True)).check(report()) == report()
    assert triage(quality=ScriptedDecisions(yes_no=False, confidence=0.5)).check(report()) == report()
    assert triage(quality=ScriptedDecisions(down=True)).check(report()) == report()
