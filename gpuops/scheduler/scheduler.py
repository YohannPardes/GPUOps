"""The job lifecycle on the control plane: submit, place each cycle, hand orders to node agents, apply their
reports. Deterministic: no LLM."""

import threading
from collections.abc import Callable
from datetime import datetime
from functools import update_wrapper
from typing import Concatenate

from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import (
    MAX_IMPORTANCE,
    MIN_IMPORTANCE,
    Assignment,
    Job,
    JobSpec,
    JobStatus,
    JobStatusReport,
    NodeOrders,
    Placement,
)
from gpuops.scheduler.placement import PlacementPolicy
from gpuops.storage.base import JobStore


class UnknownJob(LookupError):
    """The job doesn't exist, or isn't placed on the node that reports it."""


class InvalidJobState(Exception):
    """The job isn't in a state that allows this change."""


def _locked[**P, R](method: Callable[Concatenate["Scheduler", P], R]) -> Callable[Concatenate["Scheduler", P], R]:
    """Runs the method under the scheduler's lock, so each call reads and writes jobs without another in between."""

    def run(self: "Scheduler", /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self._lock:
            return method(self, *args, **kwargs)

    update_wrapper(run, method)  # keeps its name and docstring
    return run


class Scheduler:
    """Owns every job's status and placement. `cycle` places, `orders` and `report` talk to node agents, and
    `cancel`, `move` and `set_importance` carry out approved actions. Thread-safe: every public method holds one
    lock, so API threads and the tick never interleave their changes to jobs."""

    def __init__(
        self,
        jobs: JobStore,
        policy: PlacementPolicy,
        clock: Callable[[], datetime],
        new_id: Callable[[], str],
        could_rent: Callable[[JobSpec], bool] = lambda spec: False,
    ) -> None:
        """new_id: ids that sort in the order they are made; they break ties between jobs submitted in the same
        instant. could_rent: whether a cloud node could ever be rented for a job no GPU of the fleet can hold. Such a
        job stays queued with a "cloud" placement instead of being rejected."""
        self._could_rent = could_rent
        self._jobs = jobs
        self._policy = policy
        self._clock = clock
        self._new_id = new_id
        self._lock = threading.RLock()  # reentrant: cycle() calls jobs()

    @_locked
    def submit(self, spec: JobSpec) -> Job:
        """Store the job as queued. It is placed on the next cycle."""
        job = Job(id=self._new_id(), spec=spec, status="queued", submitted_at=self._clock())
        self._jobs.save(job)
        return job

    @_locked
    def get(self, job_id: str) -> Job | None:
        """The job, or None if there is no such job."""
        return self._jobs.get(job_id)

    @_locked
    def jobs(self, status: JobStatus | None = None) -> list[Job]:
        """In the order jobs are offered a GPU: highest importance first, then oldest."""
        return _in_offer_order(self._jobs.list([status] if status else None))

    @_locked
    def cycle(self, gpus: list[GpuState], vram_reserve_gb: float) -> None:
        """Offer every queued job a GPU, in the order of jobs(). `gpus` carry what is measured; the VRAM committed to
        each GPU is counted here from the jobs placed on it. A job that needs others to make room asks them to
        stop at their next checkpoint, and holds that room until they have, so no less important job takes it."""
        placed = self._placed()
        stopping = {j.id for j in placed if j.status == "stopping"}
        queued = self.jobs("queued")
        waiting = [j for j in queued if _waits_for(j, stopping)]
        holding = placed + waiting  # VRAM is committed to these
        gpus = [g.model_copy(update={"vram_committed_gb": _committed(g, holding)}) for g in gpus]
        for job in queued:
            if _waits_for(job, stopping):
                continue  # its room is being made
            running = [j for j in placed if j.status == "running"]
            placement = self._place(job, gpus, running, vram_reserve_gb)
            if placement == job.placement and placement.decision in ("queue", "cloud"):
                continue  # still waiting for the same reason: nothing to write
            job.placement = placement
            if placement.decision == "reject":
                job.status = "rejected"
                job.finished_at = self._clock()
            elif placement.decision in ("run", "preempt"):
                if placement.decision == "run":
                    job.status = "assigned"
                    placed.append(job)
                for victim in placed:
                    if victim.id in placement.preempt_job_ids:
                        victim.status = "stopping"
                        stopping.add(victim.id)
                        self._jobs.save(victim)
                holding.append(job)
                gpus = [g.model_copy(update={"vram_committed_gb": _committed(g, holding)}) for g in gpus]
            self._jobs.save(job)

    @_locked
    def estimate(self, spec: JobSpec, gpus: list[GpuState], vram_reserve_gb: float) -> Placement:
        """A dry run: where the job would go if it were submitted now, counting the VRAM committed to the jobs
        already placed. Nothing is stored."""
        placed = self._placed()
        gpus = [g.model_copy(update={"vram_committed_gb": _committed(g, placed)}) for g in gpus]
        job = Job(id="estimate", spec=spec, status="queued", submitted_at=self._clock())
        running = [j for j in placed if j.status == "running"]
        return self._place(job, gpus, running, vram_reserve_gb)

    def _place(self, job: Job, gpus: list[GpuState], running: list[Job], vram_reserve_gb: float) -> Placement:
        """The policy's placement, or "cloud" when no GPU of the fleet can hold the job but a rented one could."""
        placement = self._policy.place(job, gpus, running, vram_reserve_gb, self._clock())
        if placement.decision == "reject" and self._could_rent(job.spec):
            return Placement(decision="cloud", reason="no GPU of the fleet can hold it, but a rented one could")
        return placement

    @_locked
    def orders(self, node_id: str) -> NodeOrders:
        """Jobs assigned to the node that it must start (resume when they ran before), jobs it must stop, and
        cancelled jobs it must kill."""
        live = _in_offer_order(self._jobs.list(["assigned", "stopping", "cancelled"]))  # not every job ever stored
        on_node = [j for j in live if j.placement and j.placement.node_id == node_id]
        start = [
            Assignment(
                job_id=j.id, command=j.spec.command, gpu_indices=j.placement.gpu_indices, resume=j.resume_count > 0
            )
            for j in on_node
            if j.status == "assigned" and j.placement
        ]
        return NodeOrders(
            start=start,
            stop=[j.id for j in on_node if j.status == "stopping"],
            kill=[j.id for j in on_node if j.status == "cancelled"],  # placed and cancelled: still on the node
        )

    @_locked
    def cancel(self, job_id: str) -> Job:
        """End the job for good. A queued job is cancelled at once. A placed one is cancelled too, and stays in its
        node's orders().kill until the node reports it gone. UnknownJob if there's no such job, InvalidJobState
        if it already ended."""
        job = self._find(job_id)
        if job.status not in ACTIVE:
            raise InvalidJobState(f"{job_id} is {job.status}")
        job.status, job.finished_at = "cancelled", self._clock()
        self._jobs.save(job)
        return job

    @_locked
    def move(self, job_id: str) -> Job:
        """Ask a running job that checkpoints to stop at its next checkpoint; it then goes back to the queue and is
        placed again. UnknownJob if there's no such job, InvalidJobState for any other job."""
        job = self._find(job_id)
        if job.status != "running" or not job.spec.checkpointable:
            raise InvalidJobState(f"{job_id} is {job.status} and only a running job that checkpoints can move")
        job.status = "stopping"
        self._jobs.save(job)
        return job

    @_locked
    def set_importance(self, job_id: str, importance: int) -> Job:
        """Change a job's importance; its place in the queue and which jobs it may stop follow from it.
        UnknownJob if there's no such job, InvalidJobState if it already ended, ValueError if out of range."""
        if not MIN_IMPORTANCE <= importance <= MAX_IMPORTANCE:
            raise ValueError(f"importance must be {MIN_IMPORTANCE} to {MAX_IMPORTANCE}, not {importance}")
        job = self._find(job_id)
        if job.status not in ACTIVE:
            raise InvalidJobState(f"{job_id} is {job.status}")
        job.spec = job.spec.model_copy(update={"importance": importance})
        self._jobs.save(job)
        return job

    @_locked
    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> Job:
        """Apply what the node agent says about a job placed on it. A checkpointed job goes back to the queue.
        Raises UnknownJob if the job isn't placed on this node."""
        job = self._jobs.get(job_id)
        if (
            job is None
            or job.status not in ("assigned", "running", "stopping", "cancelled")
            or job.placement is None
            or job.placement.node_id != node_id
        ):
            raise UnknownJob(job_id)
        if job.status == "cancelled":  # being killed: it stays cancelled, and leaves the node once it has ended
            if report.status != "running":
                job.placement = None
                self._jobs.save(job)
            return job
        now = self._clock()
        previous_progress = job.progress
        job.log_tail = report.log_tail or job.log_tail
        job.progress = report.progress if report.progress is not None else job.progress
        if report.status == "running":
            if job.status == "assigned":  # a new run starts, from where the last one stopped
                job.status, job.started_at, job.progress_at_start = "running", now, previous_progress
                job.checkpoints_this_run, job.first_checkpoint_at, job.last_checkpoint_at = 0, None, None
            if report.checkpoint_at and report.checkpoint_at != job.last_checkpoint_at:
                job.checkpoints_this_run += 1
                job.first_checkpoint_at = job.first_checkpoint_at or report.checkpoint_at
                job.last_checkpoint_at = report.checkpoint_at
        elif report.status == "checkpointed":  # back to the queue, to resume from its checkpoint
            job.status, job.placement = "queued", None
            job.resume_count += 1
        else:
            job.status, job.exit_code, job.finished_at = report.status, report.exit_code, now
        self._jobs.save(job)
        return job

    def _placed(self) -> list[Job]:
        """Jobs holding VRAM on a node. A cancelled job keeps it until its node reports it gone."""
        return [j for j in self._jobs.list(["assigned", "running", "stopping", "cancelled"]) if j.placement]

    def _find(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise UnknownJob(job_id)
        return job


ACTIVE: tuple[JobStatus, ...] = ("queued", "assigned", "running", "stopping")  # not ended yet


def _in_offer_order(jobs: list[Job]) -> list[Job]:
    """Highest importance first, then oldest; the id breaks ties between jobs submitted in the same instant."""
    return sorted(jobs, key=lambda j: (-j.spec.importance, j.submitted_at, j.id))


def _waits_for(job: Job, stopping: set[str]) -> bool:
    """Whether a queued job is waiting for jobs it asked to stop."""
    return job.placement is not None and bool(set(job.placement.preempt_job_ids) & stopping)


def _committed(gpu: GpuState, placed: list[Job]) -> float:
    """VRAM promised to the jobs placed on this GPU, or waiting for room on it."""
    return sum(
        j.spec.estimated_vram_gb
        for j in placed
        if j.placement and j.placement.node_id == gpu.node_id and gpu.gpu_index in j.placement.gpu_indices
    )
