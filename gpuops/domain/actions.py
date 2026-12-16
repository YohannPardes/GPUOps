"""Actions the agent can propose. The backend's policy, not the LLM, decides whether they need approval."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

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


class ActionProposal(BaseModel):
    id: str
    kind: ActionKind
    params: dict[str, Any]
    reason: str
    incident_id: str | None = None
    permission: Permission  # set by the policy
    status: ApprovalStatus
    idempotency_key: str  # the same proposal is executed at most once
    created_at: datetime
    error: str | None = None  # why it failed
