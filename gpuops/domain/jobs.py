"""Workloads: what a user submits, where the scheduler puts it, and how it runs."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

Priority = Literal["low", "normal", "high"]
JobStatus = Literal["queued", "assigned", "running", "succeeded", "failed", "cancelled", "rejected"]
PlacementDecision = Literal["run", "queue", "reject"]


class JobSpec(BaseModel):
    name: str
    command: list[str]  # what the node agent runs, e.g. ["python", "train.py"]
    estimated_vram_gb: float = Field(gt=0)  # per GPU
    estimated_duration_minutes: float | None = None
    gpus: int = Field(default=1, ge=1)  # all on the same node
    priority: Priority = "normal"
    exclusive_gpu: bool = False
    checkpoint_supported: bool = False
    allow_cloud: bool = False
    max_cost_per_hour: float | None = None


class Placement(BaseModel):
    decision: PlacementDecision
    node_id: str | None = None  # set when decision is "run"
    gpu_indices: list[int] = []
    reason: str


class Job(BaseModel):
    id: str
    spec: JobSpec
    status: JobStatus
    placement: Placement | None = None
    submitted_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    log_tail: list[str] = []  # last output lines reported by the node agent


class JobHandle(BaseModel):
    """How a node agent's executor refers to a job it started."""

    job_id: str
    pid: int
