from fastapi import APIRouter, status

from gpuops.api.schemas import JobView
from gpuops.domain.jobs import JobSpec, JobStatus

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("", status_code=status.HTTP_201_CREATED)
def submit(spec: JobSpec) -> JobView:
    """The job starts queued; placement happens on the next cycle."""
    raise NotImplementedError


@router.get("")
def list_jobs(status: JobStatus | None = None) -> list[JobView]:
    """Queued jobs in the order they will be offered a GPU: highest importance first, then oldest."""
    raise NotImplementedError


@router.get("/{job_id}")
def get_job(job_id: str) -> JobView:
    """404 if unknown."""
    raise NotImplementedError
