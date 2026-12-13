"""How a node agent runs the jobs assigned to it."""

from abc import ABC, abstractmethod

from gpuops.domain.jobs import Job, JobHandle, RunState
from gpuops_job import JobState


class JobExecutor(ABC):
    @abstractmethod
    def start(self, job: Job, gpu_indices: list[int]) -> JobHandle:
        """Launch the job's command restricted to these GPUs (CUDA_VISIBLE_DEVICES), with the gpuops_job
        environment set. The resume folder is the same for every run of the same job id."""

    @abstractmethod
    def status(self, handle: JobHandle) -> RunState:
        """ "checkpointed" when the job exited with gpuops_job.CHECKPOINTED_EXIT_CODE."""

    @abstractmethod
    def progress(self, handle: JobHandle) -> JobState:
        """What the job last recorded through gpuops_job.checkpoint()."""

    @abstractmethod
    def logs(self, handle: JobHandle, tail: int = 200) -> list[str]:
        """The last lines of its output (stdout and stderr together)."""

    @abstractmethod
    def request_stop(self, handle: JobHandle) -> None:
        """Ask it to stop at its next checkpoint. A job that never checkpoints keeps running."""

    @abstractmethod
    def kill(self, handle: JobHandle) -> None:
        """Stop it now, losing unsaved work. Only for cancellation."""
