"""The job lifecycle on the control plane: submit, place each cycle, hand orders to node agents, apply their
reports. Deterministic: no LLM."""

from collections.abc import Callable
from datetime import datetime

from gpuops.api.schemas import JobStatusReport, NodeOrders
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
        raise NotImplementedError

    def get(self, job_id: str) -> Job | None:
        raise NotImplementedError

    def jobs(self, status: JobStatus | None = None) -> list[Job]:
        """In the order jobs are offered a GPU: highest importance first, then oldest."""
        raise NotImplementedError

    def cycle(self, gpus: list[GpuState], vram_reserve_gb: float) -> None:
        """Offer every queued job a GPU, in the order of jobs(). `gpus` carry what is measured; the VRAM committed to
        each GPU is counted here from the jobs placed on it. A job that needs others to make room asks them to
        stop at their next checkpoint, and waits until they have."""
        raise NotImplementedError

    def orders(self, node_id: str) -> NodeOrders:
        """Jobs assigned to the node that it must start (resume when they ran before), and jobs it must stop."""
        raise NotImplementedError

    def report(self, node_id: str, job_id: str, report: JobStatusReport) -> Job:
        """Apply what the node agent says about a job placed on it. A checkpointed job goes back to the queue.
        Raises UnknownJob if the job isn't placed on this node."""
        raise NotImplementedError
