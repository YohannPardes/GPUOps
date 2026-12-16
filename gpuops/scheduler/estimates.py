"""Time estimates for a running job, from what it reported. Placement and the job views both use them."""

from datetime import datetime

from gpuops.domain.jobs import Job


def remaining_s(job: Job, now: datetime) -> float | None:
    """Seconds left at the current run's pace (progress over time since it started), or None while the job has
    reported no progress."""
    if not job.progress or job.started_at is None:
        return None
    elapsed = (now - job.started_at).total_seconds()
    return elapsed * (1 - job.progress) / job.progress


def next_checkpoint_in_s(job: Job, now: datetime) -> float | None:
    """Seconds until a running checkpointable job's next checkpoint: the average gap between its checkpoints this
    run, or the spec's hint until it has two, counted from its last checkpoint (or its start). None otherwise."""
    if job.status not in ("running", "stopping") or not job.spec.checkpointable or job.started_at is None:
        return None
    if job.checkpoints_this_run >= 2 and job.first_checkpoint_at and job.last_checkpoint_at:
        every_s = (job.last_checkpoint_at - job.first_checkpoint_at).total_seconds() / (job.checkpoints_this_run - 1)
    elif job.spec.checkpoint_every_minutes:
        every_s = job.spec.checkpoint_every_minutes * 60
    else:
        return None
    since = job.last_checkpoint_at or job.started_at
    return max(0.0, every_s - (now - since).total_seconds())
