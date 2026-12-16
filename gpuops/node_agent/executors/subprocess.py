"""Runs each job as a child process of the node agent. Works on Windows and Linux."""

import os
import subprocess
from pathlib import Path

import gpuops_job
from gpuops.domain.jobs import Job, JobHandle, RunState
from gpuops.node_agent.executors.base import JobExecutor
from gpuops_job import CHECKPOINTED_EXIT_CODE, JobState, read_state


class SubprocessExecutor(JobExecutor):
    def __init__(self, work_dir: Path) -> None:
        self._work_dir = work_dir  # per job: its log, stop file, state file and resume folder
        self._processes: dict[int, subprocess.Popen[bytes]] = {}

    def start(self, job: Job, gpu_indices: list[int]) -> JobHandle:
        folder = self._folder(job.id)
        (folder / "resume").mkdir(parents=True, exist_ok=True)
        (folder / "stop").unlink(missing_ok=True)  # a stop request from an earlier run doesn't apply
        env = os.environ | {
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_indices)),
            "PYTHONUNBUFFERED": "1",
            gpuops_job.STOP_FILE_ENV: str(folder / "stop"),
            gpuops_job.STATE_FILE_ENV: str(folder / "state.json"),
            gpuops_job.RESUME_DIR_ENV: str(folder / "resume"),
        }
        with open(folder / "output.log", "wb") as log:  # a new log for every run
            process = subprocess.Popen(job.spec.command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=folder)
        self._processes[process.pid] = process
        return JobHandle(job_id=job.id, pid=process.pid)

    def status(self, handle: JobHandle) -> RunState:
        code = self._processes[handle.pid].poll()
        if code is None:
            return "running"
        return "succeeded" if code == 0 else "checkpointed" if code == CHECKPOINTED_EXIT_CODE else "failed"

    def progress(self, handle: JobHandle) -> JobState:
        return read_state(self._folder(handle.job_id) / "state.json")

    def logs(self, handle: JobHandle, tail: int = 200) -> list[str]:
        log = self._folder(handle.job_id) / "output.log"
        return log.read_text(errors="replace").splitlines()[-tail:] if log.exists() else []

    def request_stop(self, handle: JobHandle) -> None:
        (self._folder(handle.job_id) / "stop").touch()

    def kill(self, handle: JobHandle) -> None:
        process = self._processes[handle.pid]
        process.kill()
        process.wait()

    def _folder(self, job_id: str) -> Path:
        return self._work_dir / job_id
