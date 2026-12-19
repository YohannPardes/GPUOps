from datetime import timedelta
from pathlib import Path

from evaluation.case import DURATION_S, EVERY_S
from gpuops.domain.jobs import Job
from gpuops.domain.monitoring import Anomaly
from tests.modules.evaluation_world import FLEET, SCENARIOS, case_maker, corpus


def test_a_failed_job_is_the_trigger_with_its_placement_and_log(tmp_path: Path) -> None:
    case = case_maker(tmp_path)(SCENARIOS["oom-second-gpu"])
    assert isinstance(case.trigger, Job)
    assert case.trigger.status == "failed"
    assert case.trigger.placement and case.trigger.placement.node_id == "lab-server"
    assert case.trigger.placement.gpu_indices == [1]
    assert any("out of memory" in line for line in case.trigger.log_tail)
    assert case.backend.jobs.get(case.trigger.id) == case.trigger
    assert case.proposals == []


def test_an_alert_is_the_trigger_otherwise(tmp_path: Path) -> None:
    case = case_maker(tmp_path)(SCENARIOS["thermal-one-of-two"])
    assert isinstance(case.trigger, Anomaly)
    assert case.trigger.node_id == "lab-server"
    assert case.trigger.started_at == case.now


def test_every_node_has_replayed_telemetry_and_a_status_from_its_heartbeat(tmp_path: Path) -> None:
    case = case_maker(tmp_path)(SCENARIOS["server-offline"])
    status = {n.id: n.status for n in case.backend.nodes.list()}
    assert status == {n.id: ("offline" if n.id == "lab-server" else "online") for n in FLEET.nodes}
    for node in FLEET.nodes:
        latest = case.backend.metrics.latest(node.id)
        assert latest is not None and latest.collected_at <= case.now
    history = case.backend.metrics.recent("workstation", case.now - timedelta(seconds=DURATION_S))
    assert len(history) == DURATION_S // EVERY_S


def test_hot_gpu_readings_reach_the_metrics_store(tmp_path: Path) -> None:
    case = case_maker(tmp_path)(SCENARIOS["thermal-one-of-two"])
    latest = case.backend.metrics.latest("lab-server")
    assert latest is not None
    temps = {g.index: g.temperature_c for g in latest.gpus}
    assert temps[0] > 85 > temps[1]


def test_the_corpus_is_searchable_by_symptom() -> None:
    hits = corpus().search("GPU temperature high, clocks lowered by thermal slowdown")
    assert "rb-thermal" in [h.chunk.metadata.doc_id for h in hits]
