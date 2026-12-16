"""The JobExecutor contract, on the subprocess executor, with real child processes running small scripts."""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from gpuops.domain.jobs import Assignment, RunState
from gpuops.node_agent.executors.base import JobExecutor, JobHandle, JobStartFailed
from gpuops.node_agent.executors.subprocess import SubprocessExecutor
from gpuops_job import JobState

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


def run(executor: JobExecutor, script: str, gpu_indices: list[int] | None = None) -> JobHandle:
    return executor.start(assignment([sys.executable, "-c", script], gpu_indices or [0]))


def assignment(command: list[str], gpu_indices: list[int]) -> Assignment:
    return Assignment(job_id="job-1", command=command, gpu_indices=gpu_indices)


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def finished(executor: JobExecutor, handle: JobHandle) -> RunState:
    wait_until(lambda: executor.status(handle) != "running")
    return executor.status(handle)


def test_a_job_that_exits_cleanly_succeeds_and_its_output_is_kept(executor: JobExecutor) -> None:
    handle = run(executor, "print('epoch 1'); print('done')")
    assert handle.job_id == "job-1"
    assert finished(executor, handle) == "succeeded"
    assert executor.logs(handle)[-2:] == ["epoch 1", "done"]
    assert executor.logs(handle, tail=1) == ["done"]


def test_a_job_that_exits_with_an_error_fails_and_its_error_is_in_the_logs(executor: JobExecutor) -> None:
    handle = run(executor, "import sys; print('CUDA out of memory', file=sys.stderr); sys.exit(3)")
    assert finished(executor, handle) == "failed"
    assert "CUDA out of memory" in executor.logs(handle)


def test_the_job_only_sees_its_gpus_numbered_as_nvml_numbers_them(executor: JobExecutor) -> None:
    script = "import os; print(os.environ['CUDA_VISIBLE_DEVICES'], os.environ.get('CUDA_DEVICE_ORDER'))"
    handle = run(executor, script, [1, 2])
    finished(executor, handle)
    # CUDA's default order is fastest first; NVML, and so fleet.yaml and telemetry, use PCI bus order
    assert executor.logs(handle)[-1] == "1,2 PCI_BUS_ID"


def test_a_stop_request_makes_a_checkpointing_job_save_and_resume_later(executor: JobExecutor) -> None:
    handle = run(executor, CHECKPOINTING)
    wait_until(lambda: executor.progress(handle).progress is not None)
    assert executor.progress(handle).checkpoint_at is not None

    executor.request_stop(handle)
    assert finished(executor, handle) == "checkpointed"
    assert "resumed from scratch" in executor.logs(handle)

    again = run(executor, CHECKPOINTING)  # same job id: same resume folder
    wait_until(lambda: any(line.startswith("resumed from") for line in executor.logs(again)))
    assert "resumed from scratch" not in executor.logs(again)
    executor.kill(again)


def test_a_job_that_never_checkpoints_ignores_a_stop_request_until_killed(executor: JobExecutor) -> None:
    handle = run(executor, "import time; time.sleep(30)")
    executor.request_stop(handle)
    time.sleep(0.5)
    assert executor.status(handle) == "running"

    executor.kill(handle)
    assert finished(executor, handle) == "failed"


def test_a_command_that_cannot_be_launched_raises(executor: JobExecutor) -> None:
    with pytest.raises(JobStartFailed):
        executor.start(assignment(["no-such-program-gpuops"], [0]))


def test_the_job_runs_in_the_node_agents_directory(
    executor: JobExecutor, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "train.py").write_text("print('training')")
    monkeypatch.chdir(project)
    handle = executor.start(assignment([sys.executable, "train.py"], [0]))
    assert finished(executor, handle) == "succeeded"
    assert executor.logs(handle) == ["training"]


def test_a_new_run_starts_without_what_the_last_one_recorded(executor: JobExecutor) -> None:
    handle = run(executor, CHECKPOINTING)
    wait_until(lambda: executor.progress(handle).progress is not None)
    executor.request_stop(handle)
    finished(executor, handle)

    again = run(executor, "import time; time.sleep(30)")
    assert executor.progress(again) == JobState()
    executor.kill(again)
