"""Request and response bodies the domain models don't already cover.

Routes return domain models directly when their shape is already right (Job, IncidentReport, MonitoringRule,
ActionProposal); the views here combine several records or hide what a client shouldn't depend on.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from gpuops.domain.fleet import NodeKind, NodeStatus

# --- node agent ---


class Assignment(BaseModel):
    """A job the node agent must start, with the GPUs it may use."""

    job_id: str
    command: list[str]
    gpu_indices: list[int]


class JobStatusReport(BaseModel):
    """What a node agent reports about a job it runs."""

    status: Literal["running", "succeeded", "failed"]
    exit_code: int | None = None
    log_tail: list[str] = []  # the last lines of output, kept for investigations


# --- fleet ---


class GpuView(BaseModel):
    """A declared GPU with its latest measurements (None until the node first reports)."""

    index: int
    model: str  # key in the fleet.yaml catalog
    vram_total_gb: float
    utilization_pct: float | None = None
    memory_used_mb: float | None = None
    temperature_c: float | None = None


class NodeView(BaseModel):
    id: str
    kind: NodeKind
    provider: str | None = None
    status: NodeStatus
    last_seen: datetime | None = None
    cost_per_hour: float = 0.0
    gpus: list[GpuView]


# --- agent ---


class InvestigationRequest(BaseModel):
    question: str = Field(min_length=1)
    node_id: str | None = None
    gpu_index: int | None = None


class RuleFromText(BaseModel):
    text: str = Field(min_length=1)
