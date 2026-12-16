"""Time estimates for a running job, from what it reported. Placement and the job views both use them."""

from datetime import datetime

from gpuops.domain.jobs import Job


def remaining_s(job: Job, now: datetime) -> float | None:
    """Seconds left at the current run's pace (progress over time since it started), or None while the job has
    reported no progress."""
    raise NotImplementedError


def next_checkpoint_in_s(job: Job, now: datetime) -> float | None:
    """Seconds until a running checkpointable job's next checkpoint: the average gap between its checkpoints this
    run, or the spec's hint until it has two, counted from its last checkpoint (or its start). None otherwise."""
    raise NotImplementedError
