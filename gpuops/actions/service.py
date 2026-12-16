"""The life of an action: proposed, approved or rejected by a person when the policy asks for it, run once."""

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any
from uuid import uuid4

from gpuops.domain.actions import ActionKind, ActionProposal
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
        raise NotImplementedError

    def approve(self, action_id: str) -> ActionProposal:
        """ActionNotFound if unknown, NotPending unless pending. It runs on the next run_approved."""
        raise NotImplementedError

    def reject(self, action_id: str) -> ActionProposal:
        """ActionNotFound if unknown, NotPending unless pending. It never runs."""
        raise NotImplementedError

    def run_approved(self) -> list[ActionProposal]:
        """Run every approved proposal once: "executed", or "failed" when its handler raises. Returns them."""
        raise NotImplementedError
