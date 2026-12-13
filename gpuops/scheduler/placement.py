"""Where a job goes. Deterministic: the agent may suggest, but this decides."""

from abc import ABC, abstractmethod
from datetime import datetime

from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import Job, Placement


class PlacementPolicy(ABC):
    @abstractmethod
    def place(
        self, job: Job, gpus: list[GpuState], running: list[Job], vram_reserve_gb: float, now: datetime
    ) -> Placement:
        """Run on specific GPUs of one node, preempt lower jobs that checkpoint to make room, queue (may fit
        later), or reject (can never fit), with the reason. Queued jobs are offered highest importance first."""
