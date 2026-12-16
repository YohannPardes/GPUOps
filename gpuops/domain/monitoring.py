"""Monitoring: rules (built in, or written in plain language and validated into this shape) and the anomalies
they raise. Deterministic: no LLM involved once a rule exists."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Severity = Literal["info", "warning", "critical"]  # lowest first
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
    """`metric op threshold`, true on every sample of the last for_s seconds. Percentages are 0 to 100."""

    metric: Metric
    op: Comparator
    threshold: float
    for_s: float = Field(default=0, ge=0)  # must hold this long before it counts

    @model_validator(mode="after")
    def _percent_in_range(self) -> "Condition":
        if self.metric.endswith("_pct") and not 0 <= self.threshold <= 100:
            raise ValueError(f"{self.metric} is a percentage: threshold {self.threshold} is outside 0 to 100")
        return self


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
    """A saved rule: a draft with its id, built in (from fleet.yaml) or the user's."""

    id: str
    created_by: Literal["builtin", "user"]


class Anomaly(BaseModel):
    """A rule that fired."""

    rule_id: str
    node_id: str
    gpu_index: int | None = None
    severity: Severity
    started_at: datetime
    message: str
    observed: dict[str, float] = {}  # the metric values that triggered it
