"""The JobExecutor contract, on the subprocess executor, with real child processes running small scripts."""

import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gpuops.domain.jobs import Job, JobHandle, JobSpec, RunState
from gpuops.node_agent.executors.base import JobExecutor
from gpuops.node_agent.executors.subprocess import SubprocessExecutor

ROOT = Path(__file__).parents[2]  # so the scripts can import gpuops_job
TIMEOUT_S = 10

# Saves a counter as its checkpoint, and says whether it resumed from one.
CHECKPOINTING = f"""
import sys, time
sys.path.insert(0, {str(ROOT)!r})
from gpuops_job import checkpoint, resume_dir
ckpt = resume_dir() / "step.txt"
step = int(ckpt.read_text()) if ckpt.exists() else 0
print("resumed from", step if ckpt.exists() else "scratch", flush=True)
while True:
    step += 1
    checkpoint(save_and_stop=lambda: ckpt.write_text(str(step)), progress=min(step / 1000, 1))
    time.sleep(0.02)
"""


@pytest.fixture(params=[SubprocessExecutor], ids=["subprocess"])
def executor(request: pytest.FixtureRequest, tmp_path: Path) -> JobExecutor:
    make: Callable[[Path], JobExecutor] = request.param
    return make(tmp_path)


def job(script: str, job_id: str = "job-1") -> Job:
    spec = JobSpec(name=job_id, command=[sys.executable, "-c", script], estimated_vram_gb=1)
    return Job(id=job_id, spec=spec, status="assigned", submitted_at=datetime(2026, 12, 14, tzinfo=UTC))


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def finished(executor: JobExecutor, handle: JobHandle) -> RunState:
    wait_until(lambda: executor.status(handle) != "running")
    return executor.status(handle)


def test_a_job_that_exits_cleanly_succeeds_and_its_output_is_kept(executor: JobExecutor) -> None:
    handle = executor.start(job("print('epoch 1'); print('done')"), gpu_indices=[0])
    assert handle.job_id == "job-1"
    assert finished(executor, handle) == "succeeded"
    assert executor.logs(handle)[-2:] == ["epoch 1", "done"]
    assert executor.logs(handle, tail=1) == ["done"]


def test_a_job_that_exits_with_an_error_fails_and_its_error_is_in_the_logs(executor: JobExecutor) -> None:
    handle = executor.start(job("import sys; print('CUDA out of memory', file=sys.stderr); sys.exit(3)"), [0])
    assert finished(executor, handle) == "failed"
    assert "CUDA out of memory" in executor.logs(handle)


def test_the_job_only_sees_its_gpus(executor: JobExecutor) -> None:
    handle = executor.start(job("import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"), gpu_indices=[1, 2])
    finished(executor, handle)
    assert executor.logs(handle)[-1] == "1,2"


def test_a_stop_request_makes_a_checkpointing_job_save_and_resume_later(executor: JobExecutor) -> None:
    handle = executor.start(job(CHECKPOINTING), [0])
    wait_until(lambda: executor.progress(handle).progress is not None)
    assert executor.progress(handle).checkpoint_at is not None

    executor.request_stop(handle)
    assert finished(executor, handle) == "checkpointed"
    assert "resumed from scratch" in executor.logs(handle)

    again = executor.start(job(CHECKPOINTING), [0])  # same job id: same resume folder
    wait_until(lambda: any(line.startswith("resumed from") for line in executor.logs(again)))
    assert "resumed from scratch" not in executor.logs(again)
    executor.kill(again)


def test_a_job_that_never_checkpoints_ignores_a_stop_request_until_killed(executor: JobExecutor) -> None:
    handle = executor.start(job("import time; time.sleep(30)"), [0])
    executor.request_stop(handle)
    time.sleep(0.5)
    assert executor.status(handle) == "running"

    executor.kill(handle)
    assert finished(executor, handle) == "failed"
