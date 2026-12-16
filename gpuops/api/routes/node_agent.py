"""What node agents call: push telemetry, pull assignments, report job status. All need the node token."""

from fastapi import APIRouter, Depends, status

from gpuops.api.auth import require_node_token
from gpuops.domain.jobs import JobStatusReport, NodeOrders
from gpuops.domain.telemetry import TelemetryBatch

router = APIRouter(prefix="/api", tags=["node agent"], dependencies=[Depends(require_node_token)])


@router.post("/telemetry", status_code=status.HTTP_204_NO_CONTENT)
def push_telemetry(batch: TelemetryBatch) -> None:
    """404 if the node or one of its GPUs isn't declared in fleet.yaml."""
    raise NotImplementedError


@router.get("/nodes/{node_id}/assignments")
def assignments(node_id: str) -> NodeOrders:
    """Jobs placed on this node that it hasn't started yet, running jobs it must stop at their next checkpoint, and
    cancelled jobs it must kill now."""
    raise NotImplementedError


@router.post("/nodes/{node_id}/jobs/{job_id}/status", status_code=status.HTTP_204_NO_CONTENT)
def report_job_status(node_id: str, job_id: str, report: JobStatusReport) -> None:
    """404 if the job isn't placed on this node."""
    raise NotImplementedError
