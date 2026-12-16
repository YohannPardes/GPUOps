"""The life of an action: proposed, approved or rejected by a person when the policy asks for it, run once."""

import hashlib
import logging
import threading
from collections.abc import Callable, Mapping
from datetime import datetime
from uuid import uuid4

from gpuops.actions.policy import permission_for
from gpuops.domain.actions import Action, ActionKind, ActionProposal, ApprovalStatus
from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed, Notifier
from gpuops.storage.base import ActionStore

log = logging.getLogger(__name__)

ActionHandler = Callable[[ActionProposal], None]  # does the work; raises when it fails


class ActionNotFound(LookupError):
    """No proposal has this id."""


class NotPending(Exception):
    """Only a pending proposal can be approved or rejected."""


class ActionService:
    """Files proposals, takes a person's approve or reject, and runs approved ones through the handler for
    their kind. The only place an action's status changes."""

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
        # API threads (Approve/Reject taps) and the tick share proposals: every read-then-write takes turns
        self._lock = threading.Lock()

    def propose(
        self, action: Action, reason: str, incident_id: str | None = None, idempotency_key: str | None = None
    ) -> ActionProposal:
        """File a proposal; the policy sets its permission. A key already filed returns that proposal unchanged.
        Without a key, the key is the action itself within its incident: the same action proposed again for the
        same incident is filed once. One that needs approval waits as "pending" and one notification asks for it;
        the others are approved. NotificationFailed if that request can't be sent: nothing is filed, so proposing
        again asks again."""
        key = idempotency_key or _key(action, incident_id)
        with self._lock:
            return self._file(action, reason, key, incident_id)

    def _file(self, action: Action, reason: str, idempotency_key: str, incident_id: str | None) -> ActionProposal:
        if existing := self._store.find_by_key(idempotency_key):
            return existing
        kind = action.kind
        permission = permission_for(kind)
        proposal = ActionProposal(
            id=self._new_id(),
            action=action,
            reason=reason,
            incident_id=incident_id,
            permission=permission,
            status="pending" if permission == "approval" else "approved",
            idempotency_key=idempotency_key,
            created_at=self._clock(),
        )
        if permission == "approval":  # ask before filing, so a request that never left is never left waiting
            self._notifier.notify(
                Notification(
                    severity="warning",
                    title=f"Approve {kind}?",
                    text=reason,
                    incident_id=incident_id,
                    action_ids=[proposal.id],
                )
            )
        self._store.save(proposal)
        return proposal

    def proposals(self, status: ApprovalStatus | None = None) -> list[ActionProposal]:
        """Every proposal, or those with this status, oldest first."""
        return sorted(self._store.list([status] if status else None), key=lambda p: p.created_at)

    def approve(self, action_id: str) -> ActionProposal:
        """ActionNotFound if unknown, NotPending unless pending. It runs on the next run_approved."""
        return self._decide(action_id, "approved")

    def reject(self, action_id: str) -> ActionProposal:
        """ActionNotFound if unknown, NotPending unless pending. It never runs."""
        return self._decide(action_id, "rejected")

    def run_approved(self) -> list[ActionProposal]:
        """Run every approved proposal once: "executed", or "failed" with its error, reported, when its handler
        raises. It is marked "executing" first, so a run cut short by a crash is never run again. Safe across
        threads of one process; several processes would need the store to claim atomically. Returns them."""
        with self._lock:  # claim them all first; handlers then run without holding the lock
            claimed = [self._set(p, "executing") for p in self._store.list(["approved"])]
        return [self._run(proposal) for proposal in claimed]

    def _run(self, proposal: ActionProposal) -> ActionProposal:
        handler = self._handlers.get(proposal.kind)
        try:
            if handler is None:
                raise LookupError(f"no handler for {proposal.kind}")
            handler(proposal)
        except Exception as e:
            log.exception("action %s (%s) failed", proposal.id, proposal.kind)
            failed = self._set(proposal, "failed", error=str(e))
            self._report_failure(failed)
            return failed
        return self._set(proposal, "executed")

    def _report_failure(self, proposal: ActionProposal) -> None:
        note = Notification(
            severity="warning",
            title=f"{proposal.kind} failed",
            text=f"Action {proposal.id} failed: {proposal.error}",
            incident_id=proposal.incident_id,
        )
        try:
            self._notifier.notify(note)
        except NotificationFailed:  # the failure stays visible in the action list
            log.warning("could not report the failure of action %s", proposal.id)

    def _decide(self, action_id: str, status: ApprovalStatus) -> ActionProposal:
        with self._lock:
            proposal = self._store.get(action_id)
            if proposal is None:
                raise ActionNotFound(action_id)
            if proposal.status != "pending":
                raise NotPending(f"{action_id} is {proposal.status}")
            return self._set(proposal, status)

    def _set(self, proposal: ActionProposal, status: ApprovalStatus, error: str | None = None) -> ActionProposal:
        updated = proposal.model_copy(update={"status": status, "error": error})
        self._store.save(updated)
        return updated


def _key(action: Action, incident_id: str | None) -> str:
    return hashlib.sha256(f"{incident_id}:{action.model_dump_json()}".encode()).hexdigest()
