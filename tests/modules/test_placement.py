"""The placement contract, on BestFitPlacement: run, preempt, queue or reject, from GPU states alone."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import Job, JobSpec, Placement, SchedulingConfig
from gpuops.scheduler.placement import BestFitPlacement, PlacementPolicy

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
RESERVE = 2.0
SCHEDULING = SchedulingConfig(
    spare_if_progress_at_least=0.8, spare_if_remaining_under_minutes=60, resume_protection_minutes=10
)


@pytest.fixture
def policy() -> PlacementPolicy:
    return BestFitPlacement(SCHEDULING)


def gpu(
    node: str = "a", index: int = 0, total: float = 32, used: float = 0, committed: float = 0, **o: Any
) -> GpuState:
    return GpuState(
        node_id=node,
        gpu_index=index,
        node_kind=o.get("kind", "local"),
        vram_total_gb=total,
        vram_used_gb=used,
        vram_committed_gb=committed,
        cost_per_hour=o.get("cost", 0.0),
        online=o.get("online", True),
    )


def job(vram: float, job_id: str = "new", **spec: Any) -> Job:
    return Job(
        id=job_id,
        spec=JobSpec(name=job_id, command=["x"], estimated_vram_gb=vram, **spec),
        status="queued",
        submitted_at=NOW,
    )


def running_job(job_id: str, vram: float, node: str = "a", index: int = 0, minutes: float = 30, **o: Any) -> Job:
    """A job running on a GPU for a while. o: importance, checkpointable, progress, resumed (minutes ago)."""
    started = NOW - timedelta(minutes=o.get("resumed", minutes))
    return Job(
        id=job_id,
        spec=JobSpec(
            name=job_id,
            command=["x"],
            estimated_vram_gb=vram,
            importance=o.get("importance", 2),
            checkpointable=o.get("checkpointable", True),
        ),
        status="running",
        placement=Placement(decision="run", node_id=node, gpu_indices=[index], reason="test"),
        submitted_at=NOW - timedelta(minutes=minutes),
        started_at=started,
        progress=o.get("progress"),
        resume_count=1 if "resumed" in o else 0,
    )


# --- run, queue, reject ---


def test_a_job_that_fits_runs_on_that_gpu(policy: PlacementPolicy) -> None:
    placement = policy.place(job(10), [gpu("a", 0)], [], RESERVE, NOW)
    assert (placement.decision, placement.node_id, placement.gpu_indices) == ("run", "a", [0])
    assert placement.reason


def test_free_vram_counts_the_reserve_and_the_larger_of_measured_and_committed(policy: PlacementPolicy) -> None:
    # 32 - 2 reserve - max(5 measured, 12 committed) = 18 free
    assert policy.place(job(18), [gpu(used=5, committed=12)], [], RESERVE, NOW).decision == "run"
    assert policy.place(job(18.5), [gpu(used=5, committed=12)], [], RESERVE, NOW).decision == "queue"
    # a process outside GPUOps uses memory too: measured wins
    assert policy.place(job(18.5), [gpu(used=12, committed=5)], [], RESERVE, NOW).decision == "queue"


def test_best_fit_picks_the_gpu_left_with_the_least_free_vram(policy: PlacementPolicy) -> None:
    gpus = [gpu("big", 0, total=80), gpu("small", 0, total=24), gpu("tiny", 0, total=8)]
    placement = policy.place(job(10), gpus, [], RESERVE, NOW)
    assert placement.node_id == "small"


def test_a_multi_gpu_job_needs_all_its_gpus_on_one_node(policy: PlacementPolicy) -> None:
    split = [gpu("a", 0), gpu("b", 0)]
    together = [gpu("a", 0), gpu("c", 0), gpu("c", 1)]
    assert policy.place(job(20, gpus=2), split, [], RESERVE, NOW).decision != "run"
    placement = policy.place(job(20, gpus=2), together, [], RESERVE, NOW)
    assert (placement.decision, placement.node_id, sorted(placement.gpu_indices)) == ("run", "c", [0, 1])


def test_offline_gpus_are_ignored(policy: PlacementPolicy) -> None:
    placement = policy.place(job(10), [gpu("down", online=False), gpu("up", committed=10)], [], RESERVE, NOW)
    assert placement.node_id == "up"


def test_an_exclusive_job_only_takes_an_unused_gpu(policy: PlacementPolicy) -> None:
    gpus = [gpu("shared", committed=1), gpu("empty")]
    assert policy.place(job(5, exclusive_gpu=True), gpus, [], RESERVE, NOW).node_id == "empty"


def test_queue_when_it_could_fit_later_and_reject_when_it_never_can(policy: PlacementPolicy) -> None:
    busy = [gpu(committed=25)]
    assert policy.place(job(20), busy, [], RESERVE, NOW).decision == "queue"
    rejected = policy.place(job(31), busy, [], RESERVE, NOW)  # more than 32 - 2 on any GPU, even empty
    assert rejected.decision == "reject"
    assert rejected.reason


def test_gpus_over_the_jobs_cost_cap_are_ignored(policy: PlacementPolicy) -> None:
    gpus = [gpu("pricey", kind="cloud", cost=3.0), gpu("cheap", kind="cloud", cost=1.0)]
    assert policy.place(job(10, allow_cloud=True, max_cost_per_hour=2.0), gpus, [], RESERVE, NOW).node_id == "cheap"
    assert policy.place(job(10, allow_cloud=True, max_cost_per_hour=0.5), gpus, [], RESERVE, NOW).decision == "reject"


def test_cloud_gpus_are_used_only_by_jobs_that_allow_cloud(policy: PlacementPolicy) -> None:
    gpus = [gpu("local", total=80), gpu("cloud", total=24, kind="cloud", cost=2.0)]
    assert policy.place(job(10), gpus, [], RESERVE, NOW).node_id == "local"
    assert (
        policy.place(job(40), [gpu("cloud", total=80, kind="cloud", cost=2.0)], [], RESERVE, NOW).decision == "reject"
    )


def test_the_cheapest_gpu_wins_before_the_best_fit(policy: PlacementPolicy) -> None:
    gpus = [gpu("local", total=80), gpu("cloud", total=24, kind="cloud", cost=2.0)]
    assert policy.place(job(10, allow_cloud=True), gpus, [], RESERVE, NOW).node_id == "local"


def test_running_on_another_node_beats_stopping_a_job(policy: PlacementPolicy) -> None:
    running = [running_job("low", 25, node="a", importance=1, progress=0.1)]
    gpus = [gpu("a", committed=25), gpu("b", total=80)]
    placement = policy.place(job(20, importance=3), gpus, running, RESERVE, NOW)
    assert (placement.decision, placement.node_id) == ("run", "b")


# --- preemption ---


def test_a_more_important_job_preempts_the_least_important_checkpointable_jobs_it_needs(
    policy: PlacementPolicy,
) -> None:
    running = [
        running_job("imp-1", 10, importance=1, progress=0.1),
        running_job("imp-2", 10, importance=2, progress=0.1),
        running_job("imp-1b", 8, importance=1, progress=0.1),
    ]
    full = [gpu(committed=28)]  # 2 GB free

    placement = policy.place(job(12, importance=3), full, running, RESERVE, NOW)

    # least important first, and no more than needed: imp-1 alone frees 10 GB (12 free), imp-1b alone only 8
    assert placement.decision == "preempt"
    assert (placement.node_id, placement.gpu_indices) == ("a", [0])
    assert placement.preempt_job_ids == ["imp-1"]


@pytest.mark.parametrize(
    ("victim", "new_importance", "preempted"),
    [  # a job reporting no progress is never "near the end"
        (dict(importance=1, progress=0.1), 2, True),
        (dict(importance=2, progress=0.1), 2, False),  # equal importance never preempts
        (dict(importance=1, checkpointable=False, progress=0.1), 5, False),  # can't checkpoint: never
        (dict(importance=1, progress=0.85), 3, False),  # near the end by progress
        (dict(importance=1, progress=0.5, minutes=40), 3, False),  # about 40 minutes left
        (dict(importance=1, progress=0.95), 5, True),  # 5 ignores how close it is
        (dict(importance=0, progress=0.95), 1, True),  # 0 is never spared
        (dict(importance=1, resumed=5), 3, False),  # resumed 5 minutes ago: protected
        (dict(importance=1, resumed=11), 3, True),  # protection over
        (dict(importance=1, resumed=1), 5, True),  # 5 ignores protection
        (dict(importance=0, resumed=1), 1, True),  # 0 gets no protection
    ],
)
def test_preemption_rules(
    policy: PlacementPolicy, victim: dict[str, Any], new_importance: int, preempted: bool
) -> None:
    running = [running_job("victim", 25, minutes=victim.pop("minutes", 600), **victim)]
    placement = policy.place(job(25, importance=new_importance), [gpu(committed=25)], running, RESERVE, NOW)
    assert (placement.decision == "preempt" and placement.preempt_job_ids == ["victim"]) is preempted
    if not preempted:
        assert placement.decision == "queue"


def test_no_preemption_when_stopping_every_candidate_still_would_not_make_room(policy: PlacementPolicy) -> None:
    running = [running_job("small", 5, importance=1, progress=0.1), running_job("big", 20, importance=4, progress=0.1)]
    placement = policy.place(job(20, importance=3), [gpu(committed=25)], running, RESERVE, NOW)
    assert placement.decision == "queue"
    assert placement.preempt_job_ids == []
