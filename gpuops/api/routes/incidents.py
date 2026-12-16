from datetime import datetime

from fastapi import APIRouter, HTTPException, status

from gpuops.api.schemas import QuestionRequest
from gpuops.api.services import Svc
from gpuops.domain.incidents import Answer, IncidentReport

router = APIRouter(prefix="/api", tags=["incidents"])


@router.get("/incidents")
def list_incidents(services: Svc, since: datetime | None = None) -> list[IncidentReport]:
    """Newest first."""
    return services.incidents.list(since)


@router.get("/incidents/{incident_id}")
def get_incident(incident_id: str, services: Svc) -> IncidentReport:
    """404 if unknown."""
    report = services.incidents.get(incident_id)
    if report is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no incident {incident_id}")
    return report


@router.post("/questions")
def ask(request: QuestionRequest, services: Svc) -> Answer:
    """Answer a free-form question with checked evidence. If the agent finds a real problem it also files an
    IncidentReport, linked by related_incident_id. Synchronous, bounded by the agent's question budget."""
    answer, incident = services.agent.answer(request.question, request.node_id)
    if incident:
        services.desk.file(incident)
    return answer
