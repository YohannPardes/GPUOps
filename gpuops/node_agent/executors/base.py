"""How a node agent runs the jobs assigned to it."""

from abc import ABC, abstractmethod

from gpuops.domain.jobs import Job, JobHandle, JobStatus


class JobExecutor(ABC):
    @abstractmethod
    def start(self, job: Job, gpu_indices: list[int]) -> JobHandle:
        """Launch the job's command restricted to these GPUs (CUDA_VISIBLE_DEVICES)."""

    @abstractmethod
    def status(self, handle: JobHandle) -> JobStatus: ...

    @abstractmethod
    def logs(self, handle: JobHandle, tail: int = 200) -> list[str]: ...

    @abstractmethod
    def stop(self, handle: JobHandle) -> None: ...
