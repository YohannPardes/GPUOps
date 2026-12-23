"""The Scheduler contract: a job's whole lifecycle on the control plane, driven like a node agent would.
Placement itself is BestFitPlacement, whose rules are in test_placement.py."""

import threading
from collections.abc import Callable, Iterator
from itertools import count
from typing import Any

import pytest

from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import Job, JobSpec, JobStatus, JobStatusReport, SchedulingConfig
from gpuops.scheduler.estimates import remaining_s
from gpuops.scheduler.placement import BestFitPlacement
from gpuops.scheduler.scheduler import InvalidJobState, Scheduler, UnknownJob
from gpuops_job import CHECKPOINTED_EXIT_CODE
from tests.fakes import FakeClock, InMemoryJobStore

RESERVE = 2.0
FREE = 30.0  # on one 32 GB GPU
BIG = FREE - 5  # two never fit together
SCHEDULING = SchedulingConfig(
    spare_if_progress_at_least=0.8, spare_if_remaining_under_minutes=60, resume_protection_minutes=10
)


class Bench:
    """A scheduler with one node "a" and one 32 GB GPU, measured empty."""

    def __init__(self) -> None:
        self.clock = FakeClock()
        ids: Iterator[int] = count(1)
        self.store = InMemoryJobStore()
        self.scheduler = Scheduler(self.store, BestFitPlacement(SCHEDULING), self.clock, lambda: f"job-{next(ids)}")
        self.gpus = [
            GpuState(
                node_id="a",
                gpu_index=0,
                node_kind="local",
                vram_total_gb=32,
                vram_used_gb=0,
                vram_committed_gb=0,
                online=True,
            )
        ]

    def submit(self, vram: float = 10, **spec: Any) -> str:
        return self.scheduler.submit(JobSpec(name="j", command=["python", "t.py"], estimated_vram_gb=vram, **spec)).id

    def cycle(self) -> None:
        self.scheduler.cycle(self.gpus, RESERVE)

    def status(self, job_id: str) -> str:
        job = self.scheduler.get(job_id)
        assert job
        return job.status

    def report(self, job_id: str, status: str, **o: Any) -> None:
        self.scheduler.report("a", job_id, JobStatusReport.model_validate({"status": status, **o}))

    def start(self, job_id: str) -> None:
        assert job_id in [a.job_id for a in self.scheduler.orders("a").start]
        self.report(job_id, "running")

    def running(self, vram: float = BIG, **spec: Any) -> str:
        job_id = self.submit(vram, **spec)
        self.cycle()
        self.start(job_id)
        return job_id


@pytest.fixture
def bench() -> Bench:
    return Bench()


def test_a_submitted_job_is_queued_until_a_cycle_places_it(bench: Bench) -> None:
    job = bench.scheduler.submit(JobSpec(name="j", command=["x"], estimated_vram_gb=10))
    assert (job.status, job.submitted_at, job.placement) == ("queued", bench.clock(), None)
    assert bench.scheduler.get(job.id) == job
    assert bench.scheduler.get("nope") is None

    bench.cycle()

    placed = bench.scheduler.get(job.id)
    assert placed and placed.status == "assigned"
    assert placed.placement and (placed.placement.node_id, placed.placement.gpu_indices) == ("a", [0])


def test_jobs_are_listed_by_importance_then_age_and_filtered_by_status(bench: Bench) -> None:
    low = bench.submit(importance=1)
    bench.clock.advance(1)
    high_first = bench.submit(importance=4)
    bench.clock.advance(1)
    high_second = bench.submit(importance=4)

    assert [j.id for j in bench.scheduler.jobs()] == [high_first, high_second, low]
    assert [j.id for j in bench.scheduler.jobs("queued")] == [high_first, high_second, low]
    assert bench.scheduler.jobs("running") == []


class NewestFirstStore(InMemoryJobStore):
    """A store is free to list in any order: this one lists the newest first."""

    def list(self, statuses: list[JobStatus] | None = None) -> list[Job]:
        return super().list(statuses)[::-1]


def test_jobs_submitted_in_the_same_instant_keep_the_order_they_came_in() -> None:
    """new_id makes ids that sort in the order they're made: they break ties when the clock didn't move."""
    ids: Iterator[int] = count(1)
    scheduler = Scheduler(NewestFirstStore(), BestFitPlacement(SCHEDULING), FakeClock(), lambda: f"job-{next(ids)}")
    spec = JobSpec(name="j", command=["x"], estimated_vram_gb=10)
    first, second, third = (scheduler.submit(spec).id for _ in range(3))

    assert [j.id for j in scheduler.jobs()] == [first, second, third]


def test_committed_vram_counts_across_a_cycle_and_after_it(bench: Bench) -> None:
    first, second = bench.submit(BIG), bench.submit(BIG)
    bench.cycle()
    assert (bench.status(first), bench.status(second)) == ("assigned", "queued")
    bench.cycle()  # the GPU still measures empty, but the first job holds its VRAM
    assert bench.status(second) == "queued"


def test_a_job_that_can_never_fit_is_rejected(bench: Bench) -> None:
    job_id = bench.submit(FREE + 1)
    bench.cycle()
    assert bench.status(job_id) == "rejected"


def test_orders_list_assigned_jobs_until_the_node_reports_them_running(bench: Bench) -> None:
    job_id = bench.submit()
    bench.cycle()
    [assignment] = bench.scheduler.orders("a").start
    assert (assignment.job_id, assignment.command, assignment.gpu_indices, assignment.resume) == (
        job_id,
        ["python", "t.py"],
        [0],
        False,
    )
    assert bench.scheduler.orders("b").start == []

    bench.report(job_id, "running")
    job = bench.scheduler.get(job_id)
    assert job and (job.status, job.started_at) == ("running", bench.clock())
    assert bench.scheduler.orders("a").start == []


def test_reports_update_progress_logs_and_checkpoints(bench: Bench) -> None:
    job_id = bench.running(checkpointable=True)
    first = bench.clock()
    bench.report(job_id, "running", progress=0.2, log_tail=["epoch 1"], checkpoint_at=first.isoformat())
    bench.clock.advance(600)
    later = bench.clock()
    bench.report(job_id, "running", progress=0.4, checkpoint_at=later.isoformat())
    bench.report(job_id, "running", progress=0.4, checkpoint_at=later.isoformat())  # same checkpoint again

    job = bench.scheduler.get(job_id)
    assert job and (job.progress, job.log_tail) == (0.4, ["epoch 1"])
    assert (job.checkpoints_this_run, job.first_checkpoint_at, job.last_checkpoint_at) == (2, first, later)


def test_a_finished_job_frees_its_gpu(bench: Bench) -> None:
    done = bench.running()
    waiting = bench.submit(BIG)
    bench.cycle()
    assert bench.status(waiting) == "queued"

    bench.report(done, "failed", exit_code=3, log_tail=["CUDA out of memory"])
    job = bench.scheduler.get(done)
    assert job and (job.status, job.exit_code, job.finished_at) == ("failed", 3, bench.clock())

    bench.cycle()
    assert bench.status(waiting) == "assigned"


def test_a_more_important_job_stops_a_lower_one_and_takes_the_gpu_once_it_checkpointed(bench: Bench) -> None:
    low = bench.running(importance=1, checkpointable=True)
    high = bench.submit(BIG, importance=3)
    bench.cycle()
    assert bench.scheduler.orders("a").stop == [low]
    assert (bench.status(low), bench.status(high)) == ("stopping", "queued")

    bench.report(low, "running", progress=0.1)  # still working toward its checkpoint
    assert bench.status(low) == "stopping"

    bench.report(low, "checkpointed", exit_code=CHECKPOINTED_EXIT_CODE)
    job = bench.scheduler.get(low)
    assert job and (job.status, job.resume_count, job.placement) == ("queued", 1, None)
    assert bench.scheduler.orders("a").stop == []

    bench.cycle()
    assert (bench.status(high), bench.status(low)) == ("assigned", "queued")
    bench.start(high)
    bench.report(high, "succeeded", exit_code=0)
    bench.cycle()
    [resume] = bench.scheduler.orders("a").start
    assert (resume.job_id, resume.resume) == (low, True)


def test_a_waiting_job_does_not_stop_more_jobs_while_its_victims_checkpoint(bench: Bench) -> None:
    low = bench.running(12, importance=1, checkpointable=True)
    other = bench.running(12, importance=1, checkpointable=True)
    high = bench.submit(15, importance=3)  # 30 - 24 = 6 free: one 12 GB job must stop
    bench.cycle()
    [victim] = bench.scheduler.orders("a").stop
    bench.cycle()
    bench.cycle()
    assert bench.scheduler.orders("a").stop == [victim]
    assert bench.status(high) == "queued"
    assert {bench.status(low), bench.status(other)} == {"stopping", "running"}


def test_a_new_run_resets_the_run_counters(bench: Bench) -> None:
    low = bench.running(importance=1, checkpointable=True)
    bench.report(low, "running", checkpoint_at=bench.clock().isoformat())
    high = bench.submit(BIG, importance=3)
    bench.cycle()
    bench.report(low, "checkpointed")
    bench.cycle()
    bench.start(high)
    bench.report(high, "succeeded", exit_code=0)
    bench.cycle()
    bench.clock.advance(60)
    bench.start(low)

    job = bench.scheduler.get(low)
    assert job and (job.started_at, job.checkpoints_this_run, job.first_checkpoint_at) == (bench.clock(), 0, None)


def test_a_report_for_a_job_not_placed_on_the_node_is_refused(bench: Bench) -> None:
    job_id = bench.submit()
    with pytest.raises(UnknownJob):
        bench.report(job_id, "running")  # queued: not placed yet
    bench.cycle()
    with pytest.raises(UnknownJob):
        bench.scheduler.report("b", job_id, JobStatusReport(status="running"))
    with pytest.raises(UnknownJob):
        bench.report("nope", "running")


# --- changes asked for by actions ---


def test_a_queued_job_is_cancelled_at_once_and_never_placed(bench: Bench) -> None:
    job_id = bench.submit()
    bench.scheduler.cancel(job_id)
    bench.cycle()

    assert bench.status(job_id) == "cancelled"
    assert bench.scheduler.orders("a").start == []


def test_a_running_job_is_cancelled_and_killed_until_its_node_reports_it_gone(bench: Bench) -> None:
    job_id = bench.running()
    bench.scheduler.cancel(job_id)

    assert bench.status(job_id) == "cancelled"
    assert bench.scheduler.orders("a").kill == [job_id]
    bench.report(job_id, "running")  # a report sent before the kill arrived changes nothing
    assert bench.scheduler.orders("a").kill == [job_id]

    bench.report(job_id, "failed")
    assert bench.status(job_id) == "cancelled"
    assert bench.scheduler.orders("a").kill == []


def test_a_cancelled_job_frees_its_gpu_for_the_next_one(bench: Bench) -> None:
    first = bench.running()
    waiting = bench.submit(BIG)
    bench.cycle()
    assert bench.status(waiting) == "queued"

    bench.scheduler.cancel(first)
    bench.cycle()
    assert bench.status(waiting) == "queued"  # its VRAM is held until the node says it is gone
    bench.report(first, "failed")
    bench.cycle()
    assert bench.status(waiting) == "assigned"


def test_only_a_job_that_has_not_ended_can_be_cancelled(bench: Bench) -> None:
    job_id = bench.running()
    bench.report(job_id, "succeeded", exit_code=0)
    with pytest.raises(InvalidJobState):
        bench.scheduler.cancel(job_id)
    with pytest.raises(UnknownJob):
        bench.scheduler.cancel("nope")


def test_a_moved_job_stops_at_its_checkpoint_and_is_placed_again(bench: Bench) -> None:
    job_id = bench.running(checkpointable=True)
    bench.scheduler.move(job_id)
    assert bench.status(job_id) == "stopping"
    assert bench.scheduler.orders("a").stop == [job_id]

    bench.report(job_id, "checkpointed", exit_code=CHECKPOINTED_EXIT_CODE)
    bench.cycle()
    assert bench.status(job_id) == "assigned"
    assert [a.resume for a in bench.scheduler.orders("a").start] == [True]


def test_only_a_running_job_that_checkpoints_can_be_moved(bench: Bench) -> None:
    plain = bench.running()
    with pytest.raises(InvalidJobState):
        bench.scheduler.move(plain)
    queued = bench.submit()
    with pytest.raises(InvalidJobState):
        bench.scheduler.move(queued)
    with pytest.raises(UnknownJob):
        bench.scheduler.move("nope")


def test_a_new_importance_changes_the_queue_order(bench: Bench) -> None:
    first, second = bench.submit(), bench.submit()
    bench.scheduler.set_importance(second, 4)

    assert [j.id for j in bench.scheduler.jobs("queued")] == [second, first]


def test_importance_can_only_change_within_range_and_before_the_job_ends(bench: Bench) -> None:
    job_id = bench.submit()
    with pytest.raises(ValueError):
        bench.scheduler.set_importance(job_id, 99)
    bench.scheduler.cancel(job_id)
    with pytest.raises(InvalidJobState):
        bench.scheduler.set_importance(job_id, 3)


def test_a_job_waiting_for_its_victims_keeps_the_room_they_free(bench: Bench) -> None:
    first = bench.running(12, importance=1, checkpointable=True)
    second = bench.running(12, importance=1, checkpointable=True)
    high = bench.submit(15, importance=3)  # 6 GB free: one 12 GB job must stop
    small = bench.submit(5, importance=0)  # would fit in the 6 GB, but they are promised to `high`
    bench.cycle()
    assert bench.status(small) == "queued"

    [victim] = bench.scheduler.orders("a").stop
    bench.report(victim, "checkpointed")
    bench.cycle()

    assert (bench.status(high), bench.status(victim), bench.status(small)) == ("assigned", "queued", "queued")
    assert bench.scheduler.orders("a").stop == []  # nothing else is stopped
    assert {bench.status(first), bench.status(second)} == {"queued", "running"}


def test_the_time_left_of_a_resumed_job_follows_the_pace_of_its_new_run(bench: Bench) -> None:
    low = bench.running(importance=1, checkpointable=True)
    bench.report(low, "running", progress=0.5)
    high = bench.submit(BIG, importance=3)
    bench.cycle()
    bench.report(low, "checkpointed")
    bench.cycle()
    bench.start(high)
    bench.report(high, "succeeded", exit_code=0)
    bench.cycle()
    bench.start(low)  # resumes at 50%
    bench.clock.advance(10 * 60)
    bench.report(low, "running", progress=0.55)  # 5% in 10 minutes: 90 minutes left

    job = bench.scheduler.get(low)
    assert job and remaining_s(job, bench.clock()) == pytest.approx(90 * 60)


def test_a_cycle_that_changes_nothing_writes_nothing(bench: Bench) -> None:
    bench.running(BIG)
    bench.submit(BIG)
    bench.submit(BIG)
    bench.cycle()
    writes = bench.store.writes
    bench.cycle()
    assert bench.store.writes == writes


def test_a_job_no_gpu_holds_waits_for_cloud_when_a_rental_could_hold_it() -> None:
    bench = Bench()
    bench.scheduler = Scheduler(
        bench.store, BestFitPlacement(SCHEDULING), bench.clock, lambda: "big", could_rent=lambda spec: spec.allow_cloud
    )
    waits = bench.submit(FREE + 20, allow_cloud=True)
    bench.cycle()
    bench.cycle()

    job = bench.scheduler.get(waits)
    assert job is not None and job.placement is not None
    assert (job.status, job.placement.decision) == ("queued", "cloud")


def test_a_job_no_gpu_holds_and_no_rental_could_hold_is_rejected(bench: Bench) -> None:
    job_id = bench.submit(FREE + 20, allow_cloud=True)  # the bench can rent nothing
    bench.cycle()
    assert bench.status(job_id) == "rejected"


def test_an_estimate_says_when_only_a_rental_could_hold_the_job() -> None:
    bench = Bench()
    bench.scheduler = Scheduler(
        bench.store, BestFitPlacement(SCHEDULING), bench.clock, lambda: "big", could_rent=lambda spec: spec.allow_cloud
    )
    owned_only = JobSpec(name="j", command=["x"], estimated_vram_gb=FREE + 20)
    cloud = owned_only.model_copy(update={"allow_cloud": True})

    assert bench.scheduler.estimate(cloud, bench.gpus, RESERVE).decision == "cloud"
    assert bench.scheduler.estimate(owned_only, bench.gpus, RESERVE).decision == "reject"


def test_an_estimate_counts_the_vram_of_placed_jobs_and_stores_nothing(bench: Bench) -> None:
    spec = JobSpec(name="j", command=["x"], estimated_vram_gb=BIG)
    estimate = bench.scheduler.estimate(spec, bench.gpus, RESERVE)
    assert (estimate.decision, estimate.node_id, estimate.gpu_indices) == ("run", "a", [0])

    bench.running(BIG)  # the GPU is now taken, though its measurement still says empty
    assert bench.scheduler.estimate(spec, bench.gpus, RESERVE).decision == "queue"
    assert len(bench.scheduler.jobs()) == 1


class CopyingJobStore(InMemoryJobStore):
    """Hands out copies, as a database does. `during_list` runs inside the next list() call, once."""

    def __init__(self) -> None:
        super().__init__()
        self.during_list: Callable[[], None] | None = None

    def get(self, job_id: str) -> Job | None:
        job = super().get(job_id)
        return job.model_copy(deep=True) if job else None

    def list(self, statuses: list[JobStatus] | None = None) -> list[Job]:
        jobs = [j.model_copy(deep=True) for j in super().list(statuses)]
        if hook := self.during_list:
            self.during_list = None
            hook()
        return jobs


def test_a_report_that_arrives_during_a_cycle_is_not_overwritten_by_it(bench: Bench) -> None:
    store = CopyingJobStore()
    ids: Iterator[int] = count(1)
    bench.scheduler = Scheduler(store, BestFitPlacement(SCHEDULING), bench.clock, lambda: f"job-{next(ids)}")
    low = bench.running(importance=1, checkpointable=True)
    bench.submit(BIG, importance=3)  # the next cycle asks `low` to stop

    # The node reports `low` finished from another thread while the cycle is under way.
    reporter = threading.Thread(target=bench.report, args=(low, "succeeded"), kwargs={"exit_code": 0})

    def report_meanwhile() -> None:
        reporter.start()
        reporter.join(timeout=0.2)  # returns at once when nothing holds the report back

    store.during_list = report_meanwhile
    bench.cycle()
    reporter.join()

    assert bench.status(low) == "succeeded"  # not brought back as "stopping"
