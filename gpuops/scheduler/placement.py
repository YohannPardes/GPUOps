"""Where a job goes. Deterministic: the agent may suggest, but this decides."""

from abc import ABC, abstractmethod

from gpuops.domain.fleet import GpuState
from gpuops.domain.jobs import JobSpec, Placement


class PlacementPolicy(ABC):
    @abstractmethod
    def place(self, spec: JobSpec, gpus: list[GpuState], vram_reserve_gb: float) -> Placement:
        """Run on specific GPUs of one node, queue (may fit later), or reject (can never fit), with the reason."""
