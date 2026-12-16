"""The life of an action: proposed, approved or rejected by a person when the policy asks for it, run once."""

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any
from uuid import uuid4

from gpuops.actions.policy import permission_for
from gpuops.domain.actions import ActionKind, ActionProposal, ApprovalStatus
from gpuops.domain.notifications import Notification
from gpuops.notify.base import Notifier
from gpuops.storage.base import ActionStore

ActionHandler = Callable[[ActionProposal], None]  # does the work; raises when it fails


class ActionNotFound(KeyError):
    pass


class NotPending(Exception):
    """Only a pending proposal can be approved or rejected."""


class ActionService:
    def __init__(
        self,
        store: ActionStore,
        notifier: Notifier,
        handlers: Mapping[ActionKind, ActionHandler],
        clock: Callable[[], datetime],
        new_id: Callable[[], str] = lambda: uuid4().hex,
    ) -> None:
        self._store = store
        self._notifier = notifier
        self._handlers = handlers
        self._clock = clock
        self._new_id = new_id

    def propose(
        self,
        kind: ActionKind,
        params: dict[str, Any],
        reason: str,
        idempotency_key: str,
        incident_id: str | None = None,
    ) -> ActionProposal:
        """File a proposal; the policy sets its permission. A key already filed returns that proposal unchanged.
        One that needs approval waits as "pending" and one notification asks for it; the others are approved."""
        if existing := self._store.find_by_key(idempotency_key):
            return existing
        permission = permission_for(kind)
        proposal = ActionProposal(
            id=self._new_id(),
            kind=kind,
            params=params,
            reason=reason,
            incident_id=incident_id,
            permission=permission,
            status="pending" if permission == "approval" else "approved",
            idempotency_key=idempotency_key,
            created_at=self._clock(),
        )
        self._store.save(proposal)
        if permission == "approval":
            self._notifier.notify(
                Notification(
                    severity="warning",
                    title=f"Approve {kind}?",
                    text=reason,
                    incident_id=incident_id,
                    action_ids=[proposal.id],
                )
            )
        return proposal

    def approve(self, action_id: str) -> ActionProposal:
        """ActionNotFound if unknown, NotPending unless pending. It runs on the next run_approved."""
        return self._decide(action_id, "approved")

    def reject(self, action_id: str) -> ActionProposal:
        """ActionNotFound if unknown, NotPending unless pending. It never runs."""
        return self._decide(action_id, "rejected")

    def run_approved(self) -> list[ActionProposal]:
        """Run every approved proposal once: "executed", or "failed" when its handler raises. Returns them."""
        done = []
        for proposal in self._store.list(["approved"]):
            try:
                self._handlers[proposal.kind](proposal)
                status: ApprovalStatus = "executed"
            except Exception:
                status = "failed"
            done.append(self._set(proposal, status))
        return done

    def _decide(self, action_id: str, status: ApprovalStatus) -> ActionProposal:
        proposal = self._store.get(action_id)
        if proposal is None:
            raise ActionNotFound(action_id)
        if proposal.status != "pending":
            raise NotPending(f"{action_id} is {proposal.status}")
        return self._set(proposal, status)

    def _set(self, proposal: ActionProposal, status: ApprovalStatus) -> ActionProposal:
        updated = proposal.model_copy(update={"status": status})
        self._store.save(updated)
        return updated
