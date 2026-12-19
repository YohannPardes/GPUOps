from datetime import datetime

from fastapi import APIRouter, HTTPException, Query, status

from gpuops.api.schemas import FromText, JobView
from gpuops.api.services import Svc
from gpuops.domain.jobs import Job, JobSpec, JobStatus
from gpuops.scheduler.estimates import next_checkpoint_in_s, remaining_s

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("", status_code=status.HTTP_201_CREATED)
def submit(spec: JobSpec, services: Svc) -> JobView:
    """The job starts queued; placement happens on the next cycle."""
    return _view(services.scheduler.submit(spec), services.clock())


@router.post("/from-text")
def draft_from_text(request: FromText, services: Svc) -> JobSpec:
    """The LLM drafts a JobSpec from a plain-language request. Nothing is submitted: the user confirms the draft
    by sending it to POST /api/jobs. 422 if the draft doesn't validate."""
    return services.agent.draft_job(request.text)


@router.get("")
def list_jobs(
    services: Svc,
    status: JobStatus | None = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
) -> list[JobView]:
    """One page of jobs, in the order they are offered a GPU: highest importance first, then oldest."""
    jobs = services.scheduler.jobs(status)[offset : offset + limit]
    return [_view(job, services.clock()) for job in jobs]


@router.get("/{job_id}")
def get_job(job_id: str, services: Svc) -> JobView:
    """404 if unknown."""
    job = services.scheduler.get(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no job {job_id}")
    return _view(job, services.clock())


def _view(job: Job, now: datetime) -> JobView:
    remaining = remaining_s(job, now) if job.status == "running" else None  # only the current run has a pace
    return JobView(**job.model_dump(), next_checkpoint_in_s=next_checkpoint_in_s(job, now), remaining_s=remaining)
