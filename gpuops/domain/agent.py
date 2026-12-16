"""The agent section of config.yaml: how much each kind of run may spend."""

from pydantic import BaseModel, Field

from gpuops.domain.monitoring import Severity


class Budget(BaseModel):
    """The most one run may spend. A run that reaches any limit stops and concludes from what it has."""

    max_tool_calls: int = Field(ge=1)
    timeout_s: float = Field(gt=0)
    max_tokens: int = Field(ge=1)  # input + output, the whole run


class AgentLimits(BaseModel):
    """Budgets per kind of run, the stall rule and the daily token cap."""

    incident: dict[Severity, Budget]  # investigations, by the anomaly's severity
    question: Budget  # free-form questions
    drafting: Budget  # rule and job drafts
    stall_after_calls: int = Field(default=3, ge=1)  # stop when this many calls in a row add no new evidence
    daily_tokens: int = Field(ge=1)  # across all runs; past it, only deterministic work and Jev continue
