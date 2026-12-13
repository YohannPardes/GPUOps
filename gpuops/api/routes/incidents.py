from datetime import datetime

from fastapi import APIRouter

from gpuops.api.schemas import QuestionRequest
from gpuops.domain.incidents import Answer, IncidentReport

router = APIRouter(prefix="/api", tags=["incidents"])


@router.get("/incidents")
def list_incidents(since: datetime | None = None) -> list[IncidentReport]:
    """Newest first."""
    raise NotImplementedError


@router.get("/incidents/{incident_id}")
def get_incident(incident_id: str) -> IncidentReport:
    """404 if unknown."""
    raise NotImplementedError


@router.post("/questions")
def ask(request: QuestionRequest) -> Answer:
    """Answer a free-form question with checked evidence. If the agent finds a real problem it also files an
    IncidentReport, linked by related_incident_id. Synchronous, bounded by the agent's question budget."""
    raise NotImplementedError
