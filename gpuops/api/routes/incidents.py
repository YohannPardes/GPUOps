from datetime import datetime

from fastapi import APIRouter

from gpuops.api.schemas import InvestigationRequest
from gpuops.domain.incidents import IncidentReport

router = APIRouter(prefix="/api", tags=["incidents"])


@router.get("/incidents")
def list_incidents(since: datetime | None = None) -> list[IncidentReport]:
    """Newest first."""
    raise NotImplementedError


@router.get("/incidents/{incident_id}")
def get_incident(incident_id: str) -> IncidentReport:
    """404 if unknown."""
    raise NotImplementedError


@router.post("/investigations")
def investigate(request: InvestigationRequest) -> IncidentReport:
    """Answer a free-form question with a checked report. Synchronous, bounded by the agent's limits."""
    raise NotImplementedError
