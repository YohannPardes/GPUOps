"""Time estimates of a running job, from its progress and checkpoints."""

from datetime import UTC, datetime, timedelta

import pytest

from gpuops.domain.jobs import Job, JobSpec
from gpuops.scheduler.estimates import next_checkpoint_in_s, remaining_s

START = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def at(minutes: float) -> datetime:
    return START + timedelta(minutes=minutes)


def running(**o: object) -> Job:
    spec = JobSpec(name="j", command=["x"], estimated_vram_gb=1, checkpointable=True, checkpoint_every_minutes=10)
    return Job(id="j", spec=spec, status="running", submitted_at=START, started_at=START).model_copy(update=o)


def test_remaining_time_follows_the_pace_of_the_current_run() -> None:
    assert remaining_s(running(progress=0.25), at(20)) == pytest.approx(60 * 60)
    assert remaining_s(running(progress=1.0), at(20)) == 0


def test_after_a_resume_only_the_progress_of_this_run_counts() -> None:
    resumed = running(progress=0.55, progress_at_start=0.5, resume_count=1)  # 5% in 10 minutes
    assert remaining_s(resumed, at(10)) == pytest.approx(90 * 60)
    assert remaining_s(running(progress=0.5, progress_at_start=0.5), at(10)) is None  # no pace yet


def test_no_remaining_time_without_progress() -> None:
    assert remaining_s(running(), at(20)) is None
    assert remaining_s(running(progress=0.0), at(20)) is None


def test_before_two_checkpoints_the_next_one_comes_from_the_specs_hint() -> None:
    assert next_checkpoint_in_s(running(), at(4)) == pytest.approx(6 * 60)
    one = running(checkpoints_this_run=1, first_checkpoint_at=at(10), last_checkpoint_at=at(10))
    assert next_checkpoint_in_s(one, at(13)) == pytest.approx(7 * 60)


def test_after_two_checkpoints_the_next_one_comes_from_their_average_gap() -> None:
    job = running(checkpoints_this_run=3, first_checkpoint_at=at(5), last_checkpoint_at=at(15))
    assert next_checkpoint_in_s(job, at(16)) == pytest.approx(4 * 60)


def test_an_overdue_checkpoint_is_due_now() -> None:
    assert next_checkpoint_in_s(running(), at(30)) == 0


def test_no_checkpoint_estimate_for_a_job_that_isnt_running_or_cant_checkpoint() -> None:
    assert next_checkpoint_in_s(running(status="queued"), at(4)) is None
    job = running()
    job.spec.checkpointable = False
    assert next_checkpoint_in_s(job, at(4)) is None
    job = running()
    job.spec.checkpoint_every_minutes = None
    assert next_checkpoint_in_s(job, at(4)) is None
