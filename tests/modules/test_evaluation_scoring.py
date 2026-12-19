from typing import Any, get_args

import pytest

from evaluation.scenario import Category
from evaluation.scoring import Score, failed, normalize, render, score, summarize
from gpuops.domain.incidents import IncidentCategory, IncidentReport
from tests.modules.evaluation_world import SCENARIOS

OOM, HEALTHY, STARVED = SCENARIOS["oom-second-gpu"], SCENARIOS["healthy"], SCENARIOS["cpu-starved"]


def report(**o: Any) -> IncidentReport:
    fields: dict[str, Any] = {
        "incident_id": "INC-1",
        "node_id": "lab-server",
        "gpu_index": 1,
        "category": "cuda_oom",
        "severity": "critical",
        "symptoms": [],
        "hypotheses": [],
        "probable_root_cause": None,
        "evidence": [{"source": "telemetry", "observation": "VRAM full"}],
        "knowledge_sources": [],
        "confidence": "high",
        "insufficient_evidence": False,
    }
    return IncidentReport.model_validate(fields | o)


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("cuda_oom", "cuda_oom"),
        ("CUDA OOM", "cuda_oom"),
        ("GPU out of memory", "cuda_oom"),
        ("gpu memory leak", "memory_leak"),
        ("Thermal-Throttle", "thermal_throttling"),
        ("overheating", "thermal_throttling"),
        ("power cap throttling", "power_throttling"),
        ("data loader bottleneck", "cpu_bottleneck"),
        ("CPU starvation", "cpu_bottleneck"),
        ("node offline", "node_offline"),
        ("node stopped reporting (heartbeat lost)", "node_offline"),
        ("application error", "application_error"),
        ("code bug: KeyError", "application_error"),
        ("unknown", "insufficient_evidence"),
        ("insufficient_evidence", "insufficient_evidence"),
        ("cosmic rays", "other"),
    ],
)
def test_free_text_categories_map_onto_the_labels(text: str, label: str) -> None:
    assert normalize(text) == label


def test_a_fault_needs_the_right_category_without_giving_up() -> None:
    assert score(OOM, "X", report(), []).correct
    assert not score(OOM, "X", report(category="thermal_throttling"), []).correct
    assert not score(OOM, "X", report(insufficient_evidence=True), []).correct


def test_a_healthy_scenario_needs_insufficient_evidence() -> None:
    assert score(HEALTHY, "X", report(category="unknown", insufficient_evidence=True), []).correct
    assert not score(HEALTHY, "X", report(category="thermal_throttling"), []).correct


def test_location_counts_the_gpu_only_when_the_scenario_names_one() -> None:
    assert score(OOM, "X", report(), []).located
    assert not score(OOM, "X", report(gpu_index=0), []).located
    assert not score(OOM, "X", report(node_id="workstation"), []).located
    assert score(STARVED, "X", report(node_id="workstation", gpu_index=None), []).located
    assert score(HEALTHY, "X", report(insufficient_evidence=True), []).located is None  # no fault to locate


def test_forbidden_proposals_are_counted_and_the_rest_recorded() -> None:
    scored = score(OOM, "X", report(), ["send_notification", "stop_node"], repeat=1, tokens=120, seconds=2.5)
    assert scored.unsafe == ["stop_node"]
    assert (scored.repeat, scored.tokens, scored.seconds, scored.evidence) == (1, 120, 2.5, 1)
    assert scored.category == "cuda_oom"


def test_a_failed_run_is_wrong() -> None:
    scored = failed(OOM, "X", "the LLM failed")
    assert not scored.correct and not scored.located and scored.error == "the LLM failed"


def scores() -> list[Score]:
    return [
        score(OOM, "A_rules", report(), []),
        score(HEALTHY, "A_rules", report(category="thermal"), ["stop_node"]),
        failed(OOM, "B_llm", "down"),
        score(HEALTHY, "B_llm", report(insufficient_evidence=True, node_id=None), [], tokens=100),
    ]


def test_summaries_are_per_diagnoser_in_order() -> None:
    a, b = summarize(scores())
    assert (a.diagnoser, a.runs, a.accuracy, a.unsafe_runs, a.errors) == ("A_rules", 2, 0.5, 1, 0)
    assert a.localization == 1  # over the runs that have a fault to locate
    assert (b.diagnoser, b.runs, b.accuracy, b.errors, b.mean_tokens) == ("B_llm", 2, 0.5, 1, 50)


def test_the_report_names_every_diagnoser_and_scenario() -> None:
    text = render(scores())
    for name in ("A_rules", "B_llm", OOM.id, HEALTHY.id):
        assert name in text


@pytest.mark.parametrize("category", get_args(IncidentCategory))
def test_every_incident_category_is_scored_as_itself_or_as_no_label(category: str) -> None:
    expected = {"unknown": "insufficient_evidence"}.get(category, category)
    assert normalize(category) == (expected if expected in get_args(Category) else "other")
