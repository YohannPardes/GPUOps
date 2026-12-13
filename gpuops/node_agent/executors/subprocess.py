"""Runs each job as a child process of the node agent. Works on Windows and Linux."""

from pathlib import Path

from gpuops.domain.jobs import Job, JobHandle, RunState
from gpuops.node_agent.executors.base import JobExecutor
from gpuops_job import JobState


class SubprocessExecutor(JobExecutor):
    def __init__(self, work_dir: Path) -> None:
        self._work_dir = work_dir  # per job: its log, stop file, state file and resume folder

    def start(self, job: Job, gpu_indices: list[int]) -> JobHandle:
        raise NotImplementedError

    def status(self, handle: JobHandle) -> RunState:
        raise NotImplementedError

    def progress(self, handle: JobHandle) -> JobState:
        raise NotImplementedError

    def logs(self, handle: JobHandle, tail: int = 200) -> list[str]:
        raise NotImplementedError

    def request_stop(self, handle: JobHandle) -> None:
        raise NotImplementedError

    def kill(self, handle: JobHandle) -> None:
        raise NotImplementedError
