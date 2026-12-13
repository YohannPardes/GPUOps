"""Importance and checkpoints: a more important job makes less important ones stop at their next checkpoint,
and they resume later from it. Importance runs from 0 (always yields) to 5 (always wins). No LLM involved."""

import pytest

from gpuops_job import CHECKPOINTED_EXIT_CODE
from tests.e2e.conftest import E2E, FLEET, SCHEDULING, MakeE2E

LOCAL_FREE_GB = FLEET.gpu_models["rtx-5090"].vram_gb - FLEET.defaults.vram_reserve_gb
BIG = LOCAL_FREE_GB - 5  # two of these never fit together


def running(e2e: E2E, importance: int, checkpointable: bool = True) -> str:
    """Submit a job that fills most of the GPU and let the node agent start it."""
    job = e2e.submit(
        name=f"job-{importance}", estimated_vram_gb=BIG, importance=importance, checkpointable=checkpointable
    )
    e2e.settle()
    e2e.start(job.id)
    return job.id


def checkpoint_and_exit(e2e: E2E, job_id: str) -> None:
    """What the node agent reports when the job saved its state and exited on request."""
    e2e.report_job("workstation", job_id, "checkpointed", exit_code=CHECKPOINTED_EXIT_CODE, checkpointed=True)


def resumed(e2e: E2E, importance: int) -> str:
    """A job that was stopped once and has just started again from its checkpoint."""
    job_id = running(e2e, importance)
    e2e.wait(minutes=1)
    top = e2e.submit(name="top", estimated_vram_gb=BIG, importance=5)
    e2e.settle()
    checkpoint_and_exit(e2e, job_id)
    e2e.settle()
    e2e.start(top.id)
    e2e.report_job("workstation", top.id, "succeeded", exit_code=0)
    e2e.settle()
    [again] = e2e.orders().start
    assert again.job_id == job_id and again.resume
    e2e.start(job_id)
    return job_id


def test_queued_jobs_get_the_gpu_by_importance_then_by_age(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    blocker = running(e2e, importance=2, checkpointable=False)
    low = e2e.submit(name="low", estimated_vram_gb=BIG, importance=1)
    high_first = e2e.submit(name="high-first", estimated_vram_gb=BIG, importance=4)
    high_second = e2e.submit(name="high-second", estimated_vram_gb=BIG, importance=4)
    e2e.settle()

    queued = e2e.client.get("/api/jobs", params={"status": "queued"}).json()
    assert [j["id"] for j in queued] == [high_first.id, high_second.id, low.id]
    assert e2e.orders().stop == []  # the blocker can't checkpoint, so everyone waits for it

    e2e.report_job("workstation", blocker, "succeeded", exit_code=0)
    e2e.settle()
    assert [a.job_id for a in e2e.orders().start] == [high_first.id]


def test_a_more_important_job_stops_a_checkpointable_one_which_resumes_later(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    low = running(e2e, importance=1)
    e2e.wait(minutes=30)
    e2e.report_job("workstation", low, "running", progress=0.3)  # about 70 minutes left: not close to the end
    high = e2e.submit(name="high", estimated_vram_gb=BIG, importance=3)
    e2e.settle()

    assert e2e.orders().stop == [low]  # automatic: no approval needed, nothing is lost
    assert e2e.job(low).status == "stopping"
    assert e2e.job(high.id).status == "queued"  # until the GPU is actually free
    assert e2e.actions() == []

    checkpoint_and_exit(e2e, low)
    e2e.settle()
    assert e2e.job(low).status == "queued"
    assert e2e.job(low).resume_count == 1
    assert [a.job_id for a in e2e.orders().start] == [high.id]

    e2e.start(high.id)
    e2e.report_job("workstation", high.id, "succeeded", exit_code=0)
    e2e.settle()
    [resume] = e2e.orders().start
    assert resume.job_id == low
    assert resume.resume is True


@pytest.mark.parametrize(
    ("running_importance", "progress", "minutes_running", "new_importance", "stopped"),
    [
        (2, 0.85, 600, 3, False),  # past spare_if_progress_at_least: it finishes first
        (2, 0.5, 40, 3, False),  # about 40 minutes left, under spare_if_remaining_under_minutes
        (2, 0.95, 600, 5, True),  # 5 always wins, however close the other job is to the end
        (0, 0.95, 600, 1, True),  # 0 always yields, however close it is to the end
        (3, 0.1, 600, 3, False),  # equal importance never stops anyone
    ],
)
def test_who_gets_stopped_depends_on_importance_and_how_close_the_job_is_to_finishing(
    make_e2e: MakeE2E,
    running_importance: int,
    progress: float,
    minutes_running: int,
    new_importance: int,
    stopped: bool,
) -> None:
    assert SCHEDULING.spare_if_progress_at_least == 0.8 and SCHEDULING.spare_if_remaining_under_minutes == 60
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    job = running(e2e, importance=running_importance)
    e2e.wait(minutes=minutes_running)
    e2e.report_job("workstation", job, "running", progress=progress)
    e2e.submit(name="new", estimated_vram_gb=BIG, importance=new_importance)
    e2e.settle()

    assert (job in e2e.orders().stop) is stopped


def test_a_job_that_cannot_checkpoint_is_never_stopped(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    job = running(e2e, importance=0, checkpointable=False)
    top = e2e.submit(name="top", estimated_vram_gb=BIG, importance=5)
    e2e.settle()

    assert e2e.orders().stop == []
    assert e2e.job(job).status == "running"
    assert e2e.job(top.id).status == "queued"


@pytest.mark.parametrize(
    ("resumed_importance", "minutes_after_resume", "new_importance", "stopped"),
    [
        (2, 5, 3, False),  # just resumed: protected for resume_protection_minutes
        (2, 11, 3, True),  # protection over
        (2, 1, 5, True),  # 5 ignores the protection
        (0, 1, 1, True),  # 0 gets no protection
    ],
)
def test_a_just_resumed_job_is_protected_except_against_5_and_unless_it_is_0(
    make_e2e: MakeE2E, resumed_importance: int, minutes_after_resume: int, new_importance: int, stopped: bool
) -> None:
    assert SCHEDULING.resume_protection_minutes == 10
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    job = resumed(e2e, resumed_importance)
    e2e.wait(minutes=minutes_after_resume)
    e2e.submit(name="new", estimated_vram_gb=BIG, importance=new_importance)
    e2e.settle()

    assert (job in e2e.orders().stop) is stopped


def test_a_running_job_shows_its_progress_and_time_to_next_checkpoint(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    job = e2e.submit(name="training", estimated_vram_gb=10, checkpointable=True, checkpoint_every_minutes=10)
    e2e.settle()
    e2e.start(job.id)

    e2e.wait(minutes=4)
    assert e2e.job(job.id).next_checkpoint_in_s == pytest.approx(6 * 60, abs=30)  # from the spec's hint

    # it actually checkpoints every 10 minutes
    e2e.wait(minutes=6)
    e2e.report_job("workstation", job.id, "running", progress=0.25, checkpointed=True)
    e2e.wait(minutes=10)
    e2e.report_job("workstation", job.id, "running", progress=0.5, checkpointed=True)
    e2e.wait(minutes=3)

    view = e2e.job(job.id)
    assert view.progress == 0.5
    assert view.next_checkpoint_in_s == pytest.approx(7 * 60, abs=30)  # last one 3 minutes ago, every 10
    assert view.remaining_s == pytest.approx(20 * 60, abs=5 * 60)  # half done after about 20 minutes
