"""Actions the agent can propose. The backend's policy, not the LLM, decides whether they need approval."""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from gpuops.domain.jobs import MAX_IMPORTANCE, MIN_IMPORTANCE, JobSpec
from gpuops.domain.monitoring import RuleDraft, Severity

Permission = Literal["auto", "approval"]  # "approval": a person must approve it before it runs
ActionKind = Literal[
    "schedule_job",
    "cancel_job",
    "move_job",
    "change_job_importance",
    "provision_node",
    "stop_node",
    "create_monitoring_rule",
    "send_notification",
]
# "executing": its handler has started. A run cut short stays there and is never run again.
ApprovalStatus = Literal["pending", "approved", "rejected", "executing", "executed", "failed"]


# --- what each kind of action needs: the agent's tools build these, and the handlers read them ---


class ScheduleJob(BaseModel):
    kind: Literal["schedule_job"] = "schedule_job"
    spec: JobSpec


class CancelJob(BaseModel):
    kind: Literal["cancel_job"] = "cancel_job"
    job_id: str


class MoveJob(BaseModel):
    """Stop at the next checkpoint and be placed again."""

    kind: Literal["move_job"] = "move_job"
    job_id: str


class ChangeJobImportance(BaseModel):
    kind: Literal["change_job_importance"] = "change_job_importance"
    job_id: str
    importance: int = Field(ge=MIN_IMPORTANCE, le=MAX_IMPORTANCE)


class ProvisionNode(BaseModel):
    """Rent an offer, found again by its id when the action runs: the price and limits are checked then."""

    kind: Literal["provision_node"] = "provision_node"
    provider: str
    offer_id: str
    job_id: str | None = None  # the job it is rented for, if any


class StopNode(BaseModel):
    kind: Literal["stop_node"] = "stop_node"
    node_id: str


class CreateMonitoringRule(BaseModel):
    kind: Literal["create_monitoring_rule"] = "create_monitoring_rule"
    rule: RuleDraft


class SendNotification(BaseModel):
    kind: Literal["send_notification"] = "send_notification"
    severity: Severity
    title: str
    text: str


Action = Annotated[
    ScheduleJob
    | CancelJob
    | MoveJob
    | ChangeJobImportance
    | ProvisionNode
    | StopNode
    | CreateMonitoringRule
    | SendNotification,
    Field(discriminator="kind"),
]


class ActionProposal(BaseModel):
    id: str
    action: Action
    reason: str
    incident_id: str | None = None
    permission: Permission  # set by the policy
    status: ApprovalStatus
    idempotency_key: str  # the same proposal is executed at most once
    created_at: datetime
    error: str | None = None  # why it failed

    @property
    def kind(self) -> ActionKind:
        return self.action.kind
