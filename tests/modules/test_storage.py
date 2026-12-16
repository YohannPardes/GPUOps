"""The storage contracts. Each store is checked against every implementation, the SQLite stores and the in-memory
fakes the other modules' tests use, including that what was saved is still there after reopening the database."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta, timezone
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from gpuops.domain.actions import ActionProposal
from gpuops.domain.fleet import Gpu, Node
from gpuops.domain.incidents import IncidentReport
from gpuops.domain.jobs import Job, JobSpec
from gpuops.domain.monitoring import Condition, MonitoringRule
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.storage import sqlite
from gpuops.storage.base import ActionStore, IncidentStore, JobStore, MetricsStore, NodeStore, RuleStore
from tests.fakes import (
    InMemoryActionStore,
    InMemoryIncidentStore,
    InMemoryJobStore,
    InMemoryMetricsStore,
    InMemoryNodeStore,
    InMemoryRuleStore,
)
from tests.modules.samples import batch

T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)

# One class per implementation and store. A new backend adds its classes here; persistent ones take the db file.
IMPLEMENTATIONS: dict[str, dict[type, Callable[..., Any]]] = {
    "sqlite": {
        MetricsStore: sqlite.SqliteMetricsStore,
        NodeStore: sqlite.SqliteNodeStore,
        JobStore: sqlite.SqliteJobStore,
        IncidentStore: sqlite.SqliteIncidentStore,
        RuleStore: sqlite.SqliteRuleStore,
        ActionStore: sqlite.SqliteActionStore,
    },
    "memory": {
        MetricsStore: InMemoryMetricsStore,
        NodeStore: InMemoryNodeStore,
        JobStore: InMemoryJobStore,
        IncidentStore: InMemoryIncidentStore,
        RuleStore: InMemoryRuleStore,
        ActionStore: InMemoryActionStore,
    },
}
PERSISTENT = {"sqlite"}


@pytest.fixture(params=list(IMPLEMENTATIONS))
def open_store(request: pytest.FixtureRequest, tmp_path: Path) -> Callable[[type], Any]:
    """open_store(MetricsStore) -> a store on this test's database; calling it again reopens the same file.
    An in-memory store has no file, so reopening it gives back the same instance."""
    factories = IMPLEMENTATIONS[request.param]
    if request.param in PERSISTENT:
        return lambda kind: factories[kind](tmp_path / "gpuops.db")
    return cache(lambda kind: factories[kind]())


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


# --- metrics ---


def test_latest_and_recent_telemetry(open_store: Callable[[type], Any]) -> None:
    store: MetricsStore = open_store(MetricsStore)
    for s in (0, 2, 4):
        store.insert(batch("a", at(s), util=float(s)))
    store.insert(batch("b", at(3)))

    assert store.latest("a") == batch("a", at(4), util=4.0)
    assert store.latest("nobody") is None
    assert [b.collected_at for b in store.recent("a", since=at(2))] == [at(2), at(4)]


def test_gpu_history_groups_samples_into_buckets_with_averages_and_peaks(open_store: Callable[[type], Any]) -> None:
    store: MetricsStore = open_store(MetricsStore)
    for s, util, temp in [(0, 10, 50), (5, 30, 70), (10, 80, 60), (35, 0, 40)]:
        store.insert(batch("a", at(s), util=float(util), temp=float(temp)))

    points = store.gpu_history("a", 0, since=at(0), until=at(40), step_s=10)

    assert [p.ts for p in points] == [at(0), at(10), at(30)]  # the empty bucket at 20 is left out
    assert points[0].utilization_pct == 20.0
    assert (points[0].temperature_c, points[0].temperature_max_c) == (60.0, 70.0)
    assert store.gpu_history("a", 7, since=at(0), until=at(40), step_s=10) == []


def test_system_history(open_store: Callable[[type], Any]) -> None:
    store: MetricsStore = open_store(MetricsStore)
    for s, cpu, ram in [(0, 20, 1000), (5, 60, 3000)]:
        store.insert(batch("a", at(s), cpu=float(cpu), ram_mb=float(ram)))

    [point] = store.system_history("a", since=at(0), until=at(10), step_s=10)
    assert (point.ts, point.cpu_pct, point.cpu_max_pct, point.ram_used_mb) == (at(0), 40.0, 60.0, 2000.0)
    assert store.system_history("nobody", since=at(0), until=at(10), step_s=10) == []


def test_prune_deletes_old_samples_only(open_store: Callable[[type], Any]) -> None:
    store: MetricsStore = open_store(MetricsStore)
    for s in (0, 10, 20):
        store.insert(batch("a", at(s)))

    assert store.prune(before=at(15)) == 2
    assert [b.collected_at for b in store.recent("a", since=at(0))] == [at(20)]
    assert [p.ts for p in store.gpu_history("a", 0, since=at(0), until=at(30), step_s=10)] == [at(20)]
    assert [p.ts for p in store.system_history("a", since=at(0), until=at(30), step_s=10)] == [at(20)]


def test_recent_reads_only_its_node(open_store: Callable[[type], Any]) -> None:
    store: MetricsStore = open_store(MetricsStore)
    store.insert(batch("a", at(0)))
    store.insert(batch("b", at(1)))

    assert [b.node_id for b in store.recent("a", since=at(0))] == ["a"]
    assert store.recent("nobody", since=at(0)) == []


def test_history_covers_since_to_until_inclusive_with_memory_peaks_and_throttling(
    open_store: Callable[[type], Any],
) -> None:
    store: MetricsStore = open_store(MetricsStore)
    store.insert(batch("a", at(-1), mem_mb=99999.0))  # before the range
    store.insert(batch("a", at(0), mem_mb=1000.0))
    store.insert(batch("a", at(5), mem_mb=3000.0, throttle=["sw_thermal_slowdown"]))
    store.insert(batch("a", at(10), mem_mb=500.0))
    store.insert(batch("a", at(11), mem_mb=99999.0))  # after the range

    first, last = store.gpu_history("a", 0, since=at(0), until=at(10), step_s=10)

    assert (first.memory_used_mb, first.memory_used_max_mb, first.throttled) == (2000.0, 3000.0, True)
    assert (last.ts, last.memory_used_mb, last.throttled) == (at(10), 500.0, False)


def two_gpus(node_id: str, when: datetime, utils: tuple[float, float]) -> TelemetryBatch:
    """One batch from a node with GPUs 0 and 1."""
    gpu0, gpu1 = batch(node_id, when, util=utils[0]), batch(node_id, when, gpu_index=1, util=utils[1])
    return gpu0.model_copy(update={"gpus": gpu0.gpus + gpu1.gpus})


def test_each_gpu_of_a_node_has_its_own_history(open_store: Callable[[type], Any]) -> None:
    store: MetricsStore = open_store(MetricsStore)
    store.insert(two_gpus("a", at(0), utils=(10.0, 90.0)))
    store.insert(two_gpus("a", at(5), utils=(30.0, 70.0)))

    [gpu0] = store.gpu_history("a", 0, since=at(0), until=at(10), step_s=10)
    [gpu1] = store.gpu_history("a", 1, since=at(0), until=at(10), step_s=10)
    assert (gpu0.utilization_pct, gpu1.utilization_pct) == (20.0, 80.0)
    assert store.latest("a") == two_gpus("a", at(5), utils=(30.0, 70.0))


def test_times_in_other_time_zones_are_the_same_instants(open_store: Callable[[type], Any]) -> None:
    store: MetricsStore = open_store(MetricsStore)
    store.insert(batch("a", at(0).astimezone(timezone(timedelta(hours=2)))))

    assert len(store.recent("a", since=at(0))) == 1
    assert store.recent("a", since=at(1)) == []
    assert [p.ts for p in store.gpu_history("a", 0, since=at(0), until=at(10), step_s=10)] == [at(0)]


def test_telemetry_survives_a_restart(open_store: Callable[[type], Any]) -> None:
    open_store(MetricsStore).insert(batch("a", at(0), util=42.0))

    reopened: MetricsStore = open_store(MetricsStore)
    assert reopened.latest("a") == batch("a", at(0), util=42.0)
    assert len(reopened.gpu_history("a", 0, since=at(0), until=at(10), step_s=10)) == 1


# --- records ---


def node(node_id: str, status: str = "online") -> Node:
    return Node(id=node_id, kind="local", status=status, gpus=[Gpu(index=0, model="rtx-5090")])


def test_nodes_are_upserted_by_id_and_survive_a_restart(open_store: Callable[[type], Any]) -> None:
    store: NodeStore = open_store(NodeStore)
    store.upsert(node("a"))
    store.upsert(node("b"))
    store.upsert(node("a", status="offline"))

    reopened: NodeStore = open_store(NodeStore)
    assert reopened.get("a") == node("a", status="offline")
    assert sorted(n.id for n in reopened.list()) == ["a", "b"]
    assert reopened.get("nobody") is None


def job(job_id: str, status: str) -> Job:
    spec = JobSpec(name=job_id, command=["python", "x.py"], estimated_vram_gb=4)
    return Job(id=job_id, spec=spec, status=status, submitted_at=T0)


def test_jobs_are_saved_by_id_and_listed_by_status(open_store: Callable[[type], Any]) -> None:
    store: JobStore = open_store(JobStore)
    store.save(job("1", "queued"))
    store.save(job("2", "running"))
    store.save(job("1", "assigned"))

    reopened: JobStore = open_store(JobStore)
    assert reopened.get("1") == job("1", "assigned")
    assert sorted(j.id for j in reopened.list()) == ["1", "2"]
    assert [j.id for j in reopened.list(statuses=["running"])] == ["2"]
    assert sorted(j.id for j in reopened.list(statuses=["running", "assigned"])) == ["1", "2"]
    assert reopened.list(statuses=[]) == []
    assert reopened.get("nobody") is None


def report(incident_id: str, created_at: datetime | None) -> IncidentReport:
    return IncidentReport(
        incident_id=incident_id,
        category="cuda_oom",
        severity="critical",
        symptoms=[],
        hypotheses=[],
        probable_root_cause=None,
        evidence=[],
        confidence="low",
        insufficient_evidence=True,
        knowledge_sources=[],
        created_at=created_at,
    )


def test_incidents_are_listed_newest_first_and_filtered_by_time(open_store: Callable[[type], Any]) -> None:
    store: IncidentStore = open_store(IncidentStore)
    for i, s in enumerate([0, 20, 10]):
        store.save(report(f"inc-{i}", at(s)))

    reopened: IncidentStore = open_store(IncidentStore)
    assert [r.incident_id for r in reopened.list()] == ["inc-1", "inc-2", "inc-0"]
    assert [r.incident_id for r in reopened.list(since=at(10))] == ["inc-1", "inc-2"]
    assert reopened.get("inc-2") == report("inc-2", at(10))
    assert reopened.get("nobody") is None


def test_incidents_without_a_time_come_last_and_are_left_out_of_a_time_filter(
    open_store: Callable[[type], Any],
) -> None:
    store: IncidentStore = open_store(IncidentStore)
    store.save(report("undated", None))
    store.save(report("dated", at(0)))

    assert [r.incident_id for r in store.list()] == ["dated", "undated"]
    assert [r.incident_id for r in store.list(since=at(0))] == ["dated"]


def rule(rule_id: str) -> MonitoringRule:
    return MonitoringRule(
        id=rule_id,
        name=rule_id,
        conditions=[Condition(metric="gpu_temperature_c", op=">", threshold=85)],
        severity="warning",
        action="notify",
        created_by="user",
    )


def test_rules_are_saved_and_deleted(open_store: Callable[[type], Any]) -> None:
    store: RuleStore = open_store(RuleStore)
    store.save(rule("r1"))
    store.save(rule("r2"))
    store.delete("r1")
    store.delete("nobody")

    assert open_store(RuleStore).list() == [rule("r2")]


def proposal(proposal_id: str, status: str, key: str) -> ActionProposal:
    return ActionProposal(
        id=proposal_id,
        kind="cancel_job",
        params={"job_id": "1"},
        reason="test",
        permission="approval",
        status=status,
        idempotency_key=key,
        created_at=T0,
    )


def test_actions_are_found_by_id_by_idempotency_key_and_by_status(open_store: Callable[[type], Any]) -> None:
    store: ActionStore = open_store(ActionStore)
    store.save(proposal("p1", "pending", "cancel:1"))
    store.save(proposal("p2", "executed", "cancel:2"))
    store.save(proposal("p1", "approved", "cancel:1"))

    reopened: ActionStore = open_store(ActionStore)
    assert reopened.get("p1") == proposal("p1", "approved", "cancel:1")
    assert reopened.find_by_key("cancel:2") == proposal("p2", "executed", "cancel:2")
    assert reopened.find_by_key("cancel:3") is None
    assert [p.id for p in reopened.list(statuses=["approved"])] == ["p1"]
    assert sorted(p.id for p in reopened.list()) == ["p1", "p2"]
    assert reopened.list(statuses=[]) == []


def test_every_store_can_share_one_database_file(open_store: Callable[[type], Any]) -> None:
    jobs: JobStore = open_store(JobStore)
    actions: ActionStore = open_store(ActionStore)
    rules: RuleStore = open_store(RuleStore)
    jobs.save(job("x", "queued"))
    actions.save(proposal("x", "pending", "k"))
    rules.save(rule("x"))

    assert jobs.get("x") == job("x", "queued")
    assert actions.get("x") == proposal("x", "pending", "k")
    assert rules.list() == [rule("x")]
    assert open_store(NodeStore).list() == []
    assert open_store(IncidentStore).list() == []
