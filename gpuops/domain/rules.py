"""Monitoring rules: built in, or written by the user in plain language and validated into this shape."""

from typing import Literal

from pydantic import BaseModel, Field

from gpuops.domain.incidents import Severity

Metric = Literal[
    "gpu_utilization_pct",
    "gpu_memory_used_pct",
    "gpu_temperature_c",
    "gpu_power_w",
    "gpu_throttled",
    "cpu_pct",
    "ram_used_pct",
    "node_heartbeat_age_s",
]
Comparator = Literal[">", ">=", "<", "<="]


class Condition(BaseModel):
    metric: Metric
    op: Comparator
    threshold: float
    for_s: float = Field(default=0, ge=0)  # must hold this long before it counts


class RuleDraft(BaseModel):
    """What the LLM drafts from a plain-language request; the backend adds the rest."""

    name: str
    conditions: list[Condition] = Field(min_length=1)  # all must hold
    node_id: str | None = None  # None: every node
    gpu_index: int | None = None  # None: every GPU
    only_while_job_running: bool = False
    severity: Severity
    action: Literal["notify", "investigate"]
    cooldown_s: float = Field(default=600, ge=0)


class MonitoringRule(RuleDraft):
    id: str
    created_by: Literal["builtin", "user"]
