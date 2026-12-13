"""Messages to the administrator, whichever channel carries them (Telegram, ntfy)."""

from pydantic import BaseModel

from gpuops.domain.monitoring import Severity


class Notification(BaseModel):
    """Written by the backend (alerts, reports, approval requests) or by the agent for a case. Each channel
    renders it its own way: Telegram shows everything with Approve / Reject buttons, ntfy a short phone alert."""

    severity: Severity
    title: str
    text: str
    node_id: str | None = None
    rule_id: str | None = None  # the rule that fired, for an alert
    incident_id: str | None = None
    action_ids: list[str] = []  # pending proposals the reader can approve or reject
