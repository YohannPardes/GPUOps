"""Request and response bodies the domain models don't already cover.

Routes return domain models directly when their shape is already right (Job, IncidentReport, MonitoringRule,
ActionProposal); the views here combine several records or hide what a client shouldn't depend on.
"""

from pydantic import BaseModel, Field

from gpuops.domain.fleet import Gpu, Node
from gpuops.domain.jobs import Job

# --- jobs ---


class JobView(Job):
    """A job with the estimates computed when it is read."""

    next_checkpoint_in_s: float | None = None  # from the average gap between its checkpoints, or the spec's hint
    remaining_s: float | None = None  # from its progress rate


# --- fleet ---


class GpuView(Gpu):
    """A GPU with its latest measurements (None until the node first reports)."""

    vram_total_gb: float  # from the fleet.yaml catalog
    utilization_pct: float | None = None
    memory_used_mb: float | None = None
    temperature_c: float | None = None


class NodeView(Node):
    gpus: list[GpuView]  # the same GPUs, with their measurements


# --- agent ---


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1)
    node_id: str | None = None
    gpu_index: int | None = None


class FromText(BaseModel):
    """A plain-language request the agent turns into a draft (a rule or a job)."""

    text: str = Field(min_length=1)
