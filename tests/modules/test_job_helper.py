"""gpuops_job, the helper a GPU job imports: checkpoints, progress and stopping on request."""

from pathlib import Path

import pytest

import gpuops_job
from gpuops_job import CHECKPOINTED_EXIT_CODE, JobState, checkpoint, read_state, resume_dir


@pytest.fixture
def under_gpuops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The environment the node agent sets. Returns the job's folder."""
    monkeypatch.setenv(gpuops_job.STOP_FILE_ENV, str(tmp_path / "stop"))
    monkeypatch.setenv(gpuops_job.STATE_FILE_ENV, str(tmp_path / "state.json"))
    monkeypatch.setenv(gpuops_job.RESUME_DIR_ENV, str(tmp_path / "resume"))
    return tmp_path


def test_without_a_stop_request_checkpoint_records_progress_and_returns(under_gpuops: Path) -> None:
    saved: list[bool] = []

    checkpoint(save_and_stop=lambda: saved.append(True), progress=0.4)

    assert saved == []
    state = read_state(under_gpuops / "state.json")
    assert state.progress == 0.4
    assert state.checkpoint_at is not None


def test_a_stop_request_saves_then_exits_with_the_checkpointed_code(under_gpuops: Path) -> None:
    (under_gpuops / "stop").touch()
    saved: list[bool] = []

    with pytest.raises(SystemExit) as exit_:
        checkpoint(save_and_stop=lambda: saved.append(True), progress=0.5)

    assert saved == [True]
    assert exit_.value.code == CHECKPOINTED_EXIT_CODE


def test_resume_dir_is_the_folder_the_node_agent_gave_and_exists(under_gpuops: Path) -> None:
    assert resume_dir() == under_gpuops / "resume"
    assert resume_dir().is_dir()


def test_outside_gpuops_the_script_still_runs_on_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (gpuops_job.STOP_FILE_ENV, gpuops_job.STATE_FILE_ENV, gpuops_job.RESUME_DIR_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    saved: list[bool] = []

    checkpoint(save_and_stop=lambda: saved.append(True), progress=0.1)

    assert saved == []
    assert resume_dir() == tmp_path / "checkpoints"


def test_a_missing_or_unreadable_state_file_reads_as_empty(tmp_path: Path) -> None:
    assert read_state(tmp_path / "nothing.json") == JobState()
    (tmp_path / "broken.json").write_text('{"progress": 0.')
    assert read_state(tmp_path / "broken.json") == JobState()


def test_a_state_file_that_cannot_be_written_does_not_stop_the_job(under_gpuops: Path) -> None:
    (under_gpuops / "state.json").mkdir()  # stands in for a file another process holds open (Windows)
    (under_gpuops / "stop").touch()
    saved: list[bool] = []

    with pytest.raises(SystemExit) as exit_:
        checkpoint(save_and_stop=lambda: saved.append(True), progress=0.5)

    assert (saved, exit_.value.code) == ([True], CHECKPOINTED_EXIT_CODE)
