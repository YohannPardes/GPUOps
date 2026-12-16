"""Workloads: what a user submits, where the scheduler puts it, and how it runs."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# "stopping": asked to stop at its next checkpoint. A job that checkpointed goes back to "queued".
JobStatus = Literal["queued", "assigned", "running", "stopping", "succeeded", "failed", "cancelled", "rejected"]
RunState = Literal["running", "checkpointed", "succeeded", "failed"]  # a job's process, as its node sees it
PlacementDecision = Literal["run", "preempt", "queue", "reject"]

MIN_IMPORTANCE = 0  # always yields: placed last, stopped by anything above it
MAX_IMPORTANCE = 5  # always wins: stops any lower checkpointable job, whatever its progress


class JobSpec(BaseModel):
    name: str
    command: list[str]  # what the node agent runs, e.g. ["python", "train.py"]
    estimated_vram_gb: float = Field(gt=0)  # per GPU
    estimated_duration_minutes: float | None = None
    gpus: int = Field(default=1, ge=1)  # all on the same node
    importance: int = Field(default=2, ge=MIN_IMPORTANCE, le=MAX_IMPORTANCE)  # queue order: highest first
    exclusive_gpu: bool = False
    checkpointable: bool = False  # calls gpuops_job.checkpoint(save_and_stop=...); otherwise never stopped
    checkpoint_every_minutes: float | None = Field(default=None, gt=0)  # a hint until it has checkpointed
    allow_cloud: bool = False
    max_cost_per_hour: float | None = None


class SchedulingConfig(BaseModel):
    """The scheduling section of config.yaml: when a job of importance 1-4 spares a lower one."""

    spare_if_progress_at_least: float = Field(default=0.8, ge=0, le=1)
    spare_if_remaining_under_minutes: float = Field(default=60, ge=0)
    resume_protection_minutes: float = Field(default=10, ge=0)  # a just-resumed job isn't stopped again


class Placement(BaseModel):
    decision: PlacementDecision
    node_id: str | None = None  # set when decision is "run" or "preempt"
    gpu_indices: list[int] = []
    preempt_job_ids: list[str] = []  # "preempt": these stop at their next checkpoint, then this job runs
    reason: str


class Job(BaseModel):
    id: str
    spec: JobSpec
    status: JobStatus
    placement: Placement | None = None
    submitted_at: datetime
    started_at: datetime | None = None  # of the current run: reset when it resumes
    finished_at: datetime | None = None
    exit_code: int | None = None
    log_tail: list[str] = []  # last output lines reported by the node agent
    progress: float | None = Field(default=None, ge=0, le=1)  # reported by the job itself, over all its runs
    progress_at_start: float | None = Field(default=None, ge=0, le=1)  # of the current run: where it resumed
    resume_count: int = 0
    checkpoints_this_run: int = 0
    first_checkpoint_at: datetime | None = None  # of the current run
    last_checkpoint_at: datetime | None = None
