"""Request and response bodies the domain models don't already cover.

Routes return domain models directly when their shape is already right (Job, IncidentReport, MonitoringRule,
ActionProposal); the views here combine several records or hide what a client shouldn't depend on.
"""

from datetime import datetime

from pydantic import BaseModel, Field

from gpuops.domain.fleet import Gpu, Node
from gpuops.domain.jobs import Job, RunState

# --- node agent ---


class Assignment(BaseModel):
    """A job the node agent must start, with the GPUs it may use."""

    job_id: str
    command: list[str]
    gpu_indices: list[int]
    resume: bool = False  # the job ran before and checkpointed: it should load its checkpoint


class NodeOrders(BaseModel):
    """What a node agent must do now: start these jobs, and ask these to stop at their next checkpoint."""

    start: list[Assignment] = []
    stop: list[str] = []  # job ids


class JobStatusReport(BaseModel):
    """What a node agent reports about a job it runs. It may report a running job again to update progress."""

    status: RunState  # checkpointed: saved and exited on request
    exit_code: int | None = None
    log_tail: list[str] = []  # the last lines of output, kept for investigations
    progress: float | None = Field(default=None, ge=0, le=1)
    checkpoint_at: datetime | None = None  # when the job last reached a checkpoint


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
