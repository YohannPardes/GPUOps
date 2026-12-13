"""Where a job goes. Deterministic: the agent may suggest, but this decides."""

from abc import ABC, abstractmethod
from datetime import datetime

from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import Job, Placement, SchedulingConfig


class PlacementPolicy(ABC):
    @abstractmethod
    def place(
        self, job: Job, gpus: list[GpuState], running: list[Job], vram_reserve_gb: float, now: datetime
    ) -> Placement:
        """Run on specific GPUs of one node, preempt lower jobs that checkpoint to make room, queue (may fit
        later), or reject (can never fit), with the reason. Queued jobs are offered highest importance first."""


class BestFitPlacement(PlacementPolicy):
    """Free VRAM of a GPU = total - reserve - max(measured, committed). Among the GPUs where the job fits,
    it takes the one that leaves the least free VRAM, so big GPUs stay available for big jobs."""

    def __init__(self, scheduling: SchedulingConfig) -> None:
        self._scheduling = scheduling

    def place(
        self, job: Job, gpus: list[GpuState], running: list[Job], vram_reserve_gb: float, now: datetime
    ) -> Placement:
        raise NotImplementedError
