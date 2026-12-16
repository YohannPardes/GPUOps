"""What the agent concludes: an IncidentReport for a problem, an Answer for a question. Both are grounded:
the backend keeps only evidence and sources that really came from the tools and the knowledge base."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from gpuops.domain.monitoring import Severity

Confidence = Literal["low", "medium", "high"]  # an assessment, not a calibrated probability


class Evidence(BaseModel):
    source: str  # a tool name or a knowledge document id
    observation: str
    timestamp: str | None = None


class Grounded(BaseModel):
    """The claims the backend checks, shared by every conclusion of the agent."""

    evidence: list[Evidence]
    knowledge_sources: list[str]  # knowledge document ids
    confidence: Confidence
    insufficient_evidence: bool


class Finding(Grounded):
    """What the model concludes about a problem: the part of an IncidentReport it fills in itself."""

    node_id: str | None = None
    gpu_index: int | None = None
    category: str
    severity: Severity
    symptoms: list[str]
    hypotheses: list[str]
    probable_root_cause: str | None


class IncidentReport(Finding):
    """A Finding the backend has checked and filed."""

    incident_id: str
    action_ids: list[str] = []  # the ActionProposals filed during the investigation
    created_at: datetime | None = None  # set by the backend


class Answer(Grounded):
    """The reply to a free-form question. An IncidentReport is filed too only when the agent finds a real problem."""

    answer: str
    related_incident_id: str | None = None
