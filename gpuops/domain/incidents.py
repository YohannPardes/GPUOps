"""Anomalies found by the rule engine, and the agent's structured incident report."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel

Severity = Literal["info", "warning", "critical"]
Confidence = Literal["low", "medium", "high"]
Risk = Literal["low", "medium", "high"]


class Anomaly(BaseModel):
    """A rule that fired. Deterministic: no LLM involved."""

    rule_id: str
    node_id: str
    gpu_index: int | None = None
    severity: Severity
    started_at: datetime
    message: str
    observed: dict[str, float] = {}  # the metric values that triggered it


class Evidence(BaseModel):
    source: str  # a tool name or a knowledge document id
    observation: str
    timestamp: str | None = None


class RecoveryAction(BaseModel):
    action_id: str
    description: str
    risk: Risk
    requires_approval: bool  # the agent's view only: the action policy decides


class IncidentReport(BaseModel):
    incident_id: str
    node_id: str | None = None
    gpu_index: int | None = None
    category: str
    severity: Severity
    symptoms: list[str]
    hypotheses: list[str]
    probable_root_cause: str | None
    evidence: list[Evidence]
    confidence: Confidence  # an assessment, not a calibrated probability
    insufficient_evidence: bool
    recommended_actions: list[RecoveryAction]
    knowledge_sources: list[str]
    created_at: datetime | None = None  # set by the backend


class Answer(BaseModel):
    """The reply to a free-form question. Filed alongside an IncidentReport only when the agent finds a real problem."""

    answer: str
    evidence: list[Evidence]
    knowledge_sources: list[str]
    confidence: Confidence
    insufficient_evidence: bool
    related_incident_id: str | None = None


class Notification(BaseModel):
    """A message the agent writes for a case. The backend deduplicates and rate-limits it before sending."""

    title: str
    severity: Severity
    problem: str
    proposed_fix: str | None = None
    incident_id: str | None = None
    action_ids: list[str] = []  # pending proposals the message asks the reader to approve or reject
