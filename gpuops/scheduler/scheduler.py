"""The job lifecycle on the control plane: submit, place each cycle, hand orders to node agents, apply their
reports. Deterministic: no LLM."""

from collections.abc import Callable
from datetime import datetime

from gpuops.api.schemas import Assignment, JobStatusReport, NodeOrders
from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import Job, JobSpec, JobStatus
from gpuops.scheduler.placement import PlacementPolicy
from gpuops.storage.base import JobStore


class UnknownJob(LookupError):
    """The job doesn't exist, or isn't placed on the node that reports it."""


class Scheduler:
    def __init__(
        self, jobs: JobStore, policy: PlacementPolicy, clock: Callable[[], datetime], new_id: Callable[[], str]
    ) -> None:
        self._jobs = jobs
        self._policy = policy
        self._clock = clock
        self._new_id = new_id

    def submit(self, spec: JobSpec) -> Job:
        """Store the job as queued. It is placed on the next cycle."""
        job = Job(id=self._new_id(), spec=spec, status="queued", submitted_at=self._clock())
        self._jobs.save(job)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def jobs(self, status: JobStatus | None = None) -> list[Job]:
        """In the order jobs are offered a GPU: highest importance first, then oldest."""
        return _in_offer_order(self._jobs.list([status] if status else None))

    def cycle(self, gpus: list[GpuState], vram_reserve_gb: float) -> None:
        """Offer every queued job a GPU, in the order of jobs(). `gpus` carry what is measured; the VRAM committed to
        each GPU is counted here from the jobs placed on it. A job that needs others to make room asks them to
        stop at their next checkpoint, and holds that room until they have, so no less important job takes it."""
        placed = self._jobs.list(["assigned", "running", "stopping"])
        stopping = {j.id for j in placed if j.status == "stopping"}
        queued = self.jobs("queued")
        waiting = [j for j in queued if _waits_for(j, stopping)]
        holding = placed + waiting  # VRAM is committed to these
        gpus = [g.model_copy(update={"vram_committed_gb": _committed(g, holding)}) for g in gpus]
        for job in queued:
            if _waits_for(job, stopping):
                continue  # its room is being made
            running = [j for j in placed if j.status == "running"]
            placement = self._policy.place(job, gpus, running, vram_reserve_gb, self._clock())
            if placement == job.placement and placement.decision == "queue":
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

    def orders(self, node_id: str) -> NodeOrders:
        """Jobs assigned to the node that it must start (resume when they ran before), and jobs it must stop."""
        live = _in_offer_order(self._jobs.list(["assigned", "stopping"]))  # not every job ever stored
        on_node = [j for j in live if j.placement and j.placement.node_id == node_id]
        start = [
            Assignment(
                job_id=j.id, command=j.spec.command, gpu_indices=j.placement.gpu_indices, resume=j.resume_count > 0
            )
            for j in on_node
            if j.status == "assigned" and j.placement
        ]
        return NodeOrders(start=start, stop=[j.id for j in on_node if j.status == "stopping"])

    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> Job:
        """Apply what the node agent says about a job placed on it. A checkpointed job goes back to the queue.
        Raises UnknownJob if the job isn't placed on this node."""
        job = self._jobs.get(job_id)
        if (
            job is None
            or job.status not in ("assigned", "running", "stopping")
            or job.placement is None
            or job.placement.node_id != node_id
        ):
            raise UnknownJob(job_id)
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


def _in_offer_order(jobs: list[Job]) -> list[Job]:
    return sorted(jobs, key=lambda j: (-j.spec.importance, j.submitted_at))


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
