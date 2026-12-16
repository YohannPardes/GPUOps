"""Runs each job as a child process of the node agent. Works on Windows and Linux."""

import os
import subprocess
from pathlib import Path

import gpuops_job
from gpuops.domain.jobs import Assignment, RunState
from gpuops.node_agent.executors.base import JobExecutor, JobHandle, JobStartFailed
from gpuops_job import CHECKPOINTED_EXIT_CODE, JobState, read_state

LOG_TAIL_BYTES = 256 * 1024  # enough for the last few hundred lines


class SubprocessExecutor(JobExecutor):
    """Each job is a child process. Its files live in work_dir/<job_id>/: output.log, stop, state.json, resume/."""

    def __init__(self, work_dir: Path) -> None:
        self._work_dir = work_dir  # per job: its log, stop file, state file and resume folder
        self._processes: dict[int, subprocess.Popen[bytes]] = {}  # running, by pid
        self._exit_codes: dict[int, int] = {}  # ended, by pid

    def start(self, assignment: Assignment) -> JobHandle:
        command, folder = assignment.command, self._folder(assignment.job_id)
        (folder / "resume").mkdir(parents=True, exist_ok=True)
        for leftover in ("stop", "state.json"):  # a stop request or state from an earlier run doesn't apply
            (folder / leftover).unlink(missing_ok=True)
        env = os.environ | {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",  # number GPUs as NVML does, not fastest first
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, assignment.gpu_indices)),
            "PYTHONUNBUFFERED": "1",
            gpuops_job.STOP_FILE_ENV: str(folder / "stop"),
            gpuops_job.STATE_FILE_ENV: str(folder / "state.json"),
            gpuops_job.RESUME_DIR_ENV: str(folder / "resume"),
        }
        with open(folder / "output.log", "wb") as log:  # a new log for every run
            try:  # runs in the agent's directory, so the command's relative paths work
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            except OSError as error:
                raise JobStartFailed(f"{command[0]}: {error}") from error
        self._processes[process.pid] = process
        self._exit_codes.pop(process.pid, None)  # the OS may reuse the pid of an ended run
        return JobHandle(job_id=assignment.job_id, pid=process.pid)

    def status(self, handle: JobHandle) -> RunState:
        code = self._exit_codes.get(handle.pid)
        if code is None:
            code = self._processes[handle.pid].poll()
            if code is None:
                return "running"
            self._exit_codes[handle.pid] = code
            del self._processes[handle.pid]  # a long-lived agent keeps no ended processes
        return "succeeded" if code == 0 else "checkpointed" if code == CHECKPOINTED_EXIT_CODE else "failed"

    def progress(self, handle: JobHandle) -> JobState:
        return read_state(self._folder(handle.job_id) / "state.json")

    def logs(self, handle: JobHandle, tail: int = 200) -> list[str]:
        log = self._folder(handle.job_id) / "output.log"
        if not log.exists():
            return []
        with open(log, "rb") as f:  # read only the end: training logs grow to gigabytes
            f.seek(max(0, f.seek(0, os.SEEK_END) - LOG_TAIL_BYTES))
            return f.read().decode(errors="replace").splitlines()[-tail:]

    def request_stop(self, handle: JobHandle) -> None:
        (self._folder(handle.job_id) / "stop").touch()

    def kill(self, handle: JobHandle) -> None:
        process = self._processes.get(handle.pid)
        if process:  # not already ended
            process.kill()
            process.wait()

    def _folder(self, job_id: str) -> Path:
        return self._work_dir / job_id
