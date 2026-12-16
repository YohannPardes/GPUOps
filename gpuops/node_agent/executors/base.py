"""How a node agent runs the jobs assigned to it."""

from abc import ABC, abstractmethod

from pydantic import BaseModel

from gpuops.api.schemas import Assignment
from gpuops.domain.jobs import RunState
from gpuops_job import JobState


class JobHandle(BaseModel):
    """How an executor refers to a job it started."""

    job_id: str
    pid: int


class JobStartFailed(Exception):
    """The job's command could not be launched (for example, the program doesn't exist)."""


class JobExecutor(ABC):
    @abstractmethod
    def start(self, assignment: Assignment) -> JobHandle:
        """Launch the job's command in the node agent's working directory, restricted to its GPUs
        (CUDA_VISIBLE_DEVICES), with the gpuops_job environment set. The resume folder is the same for every run of
        the same job id; what an earlier run recorded is cleared. Raises JobStartFailed if it can't be launched."""

    @abstractmethod
    def status(self, handle: JobHandle) -> RunState:
        """ "checkpointed" when the job exited with gpuops_job.CHECKPOINTED_EXIT_CODE."""

    @abstractmethod
    def progress(self, handle: JobHandle) -> JobState:
        """What this run last recorded through gpuops_job.checkpoint(); empty until it does."""

    @abstractmethod
    def logs(self, handle: JobHandle, tail: int = 200) -> list[str]:
        """The last lines of its output (stdout and stderr together)."""

    @abstractmethod
    def request_stop(self, handle: JobHandle) -> None:
        """Ask it to stop at its next checkpoint. A job that never checkpoints keeps running."""

    @abstractmethod
    def kill(self, handle: JobHandle) -> None:
        """Stop it now, losing unsaved work. Does nothing if it already ended."""
