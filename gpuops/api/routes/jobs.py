from fastapi import APIRouter, status

from gpuops.domain.jobs import Job, JobSpec, JobStatus

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("", status_code=status.HTTP_201_CREATED)
def submit(spec: JobSpec) -> Job:
    """The job starts queued; placement happens on the next cycle."""
    raise NotImplementedError


@router.get("")
def list_jobs(status: JobStatus | None = None) -> list[Job]:
    raise NotImplementedError


@router.get("/{job_id}")
def get_job(job_id: str) -> Job:
    """404 if unknown."""
    raise NotImplementedError
