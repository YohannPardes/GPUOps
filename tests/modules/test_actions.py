"""The action service: the policy decides what waits for a person, and every proposal runs at most once."""

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import get_args

import pytest
from pydantic import ValidationError

from gpuops.actions.service import ActionNotFound, ActionService, NotPending
from gpuops.domain.actions import (
    Action,
    ActionKind,
    ActionProposal,
    ChangeJobImportance,
    CreateMonitoringRule,
    ProvisionNode,
    SendNotification,
    StopNode,
)
from gpuops.domain.monitoring import Condition, RuleDraft
from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed
from tests.fakes import FakeClock, InMemoryActionStore, RecordingNotifier

RENT = ProvisionNode(provider="simulated", offer_id="a100-80gb-x1-0", job_id="job-1")
STOP = StopNode(node_id="cloud-1")


class Crash(BaseException):
    """The process dies in the middle of a handler."""


class DownOnce(RecordingNotifier):
    """A channel that is down for its first message, then back."""

    def __init__(self) -> None:
        super().__init__()
        self.down = True

    def notify(self, notification: Notification) -> None:
        if self.down:
            self.down = False
            raise NotificationFailed("channel down")
        super().notify(notification)


class Harness:
    def __init__(self, failing: BaseException | None = None, notifier: RecordingNotifier | None = None) -> None:
        self.notifier = notifier or RecordingNotifier()
        self.store = InMemoryActionStore()
        self.ran: list[ActionProposal] = []
        self.seen_while_running: list[str] = []

        def handler(proposal: ActionProposal) -> None:
            self.seen_while_running += [p.status for p in self.store.list() if p.id == proposal.id]
            if failing:
                raise failing
            self.ran.append(proposal)

        kinds: list[ActionKind] = ["provision_node", "send_notification"]
        self.service = ActionService(self.store, self.notifier, dict.fromkeys(kinds, handler), FakeClock())

    def rent(self, key: str = "burst:job-1") -> ActionProposal:
        return self.service.propose(RENT, "too big for local GPUs", idempotency_key=key)


def test_an_action_that_needs_approval_waits_and_asks_once() -> None:
    h = Harness()

    proposal = h.rent()
    assert h.rent() == proposal  # proposing again with the same key changes nothing

    assert (proposal.permission, proposal.status) == ("approval", "pending")
    assert [n.action_ids for n in h.notifier.sent] == [[proposal.id]]
    assert h.service.run_approved() == []
    assert h.ran == []


def test_an_approved_action_runs_once() -> None:
    h = Harness()
    proposal = h.rent()

    assert h.service.approve(proposal.id).status == "approved"
    [done] = h.service.run_approved()

    assert done.status == "executed"
    assert [p.id for p in h.ran] == [proposal.id]
    assert h.service.run_approved() == []
    assert h.rent() == done  # a key already executed is never filed again


def test_only_a_pending_action_can_be_approved_or_rejected() -> None:
    h = Harness()
    proposal = h.rent()

    assert h.service.reject(proposal.id).status == "rejected"
    with pytest.raises(NotPending):
        h.service.approve(proposal.id)
    with pytest.raises(NotPending):
        h.service.reject(proposal.id)
    with pytest.raises(ActionNotFound):
        h.service.approve("never-proposed")
    assert h.service.run_approved() == []


def test_an_action_without_approval_runs_without_asking() -> None:
    h = Harness()

    proposal = h.service.propose(
        SendNotification(severity="info", title="hi", text="hi"), "the agent wants to say hi", idempotency_key="note:1"
    )

    assert proposal.permission == "auto"
    assert h.notifier.sent == []
    assert [p.status for p in h.service.run_approved()] == ["executed"]


def test_a_failing_action_is_marked_failed_with_its_reason_reported_and_not_retried() -> None:
    notifier = RecordingNotifier()
    h = Harness(failing=RuntimeError("the provider said no"), notifier=notifier)
    proposal = h.rent()
    h.service.approve(proposal.id)

    [done] = h.service.run_approved()

    assert (done.status, done.error) == ("failed", "the provider said no")
    assert h.store.get(proposal.id) == done
    [report] = notifier.sent[1:]  # after the approval request
    assert report.action_ids == []  # nothing left to approve
    assert proposal.id in report.text and "the provider said no" in report.text
    assert h.service.run_approved() == []


def test_an_action_runs_as_executing_and_a_run_cut_short_never_runs_again() -> None:
    h = Harness(failing=Crash())
    proposal = h.rent()
    h.service.approve(proposal.id)

    with pytest.raises(Crash):
        h.service.run_approved()

    assert h.seen_while_running == ["executing"]
    assert h.service.run_approved() == []  # at most once, even across a crash
    assert h.seen_while_running == ["executing"]
    assert [p.status for p in h.store.list()] == ["executing"]


def test_an_action_nobody_can_run_fails_with_the_reason() -> None:
    h = Harness()
    rule = RuleDraft(
        name="vram",
        conditions=[Condition(metric="gpu_memory_used_pct", op=">", threshold=90)],
        severity="warning",
        action="notify",
    )
    h.service.propose(CreateMonitoringRule(rule=rule), "the admin asked")

    [done] = h.service.run_approved()

    assert done.status == "failed"
    assert done.error is not None and "create_monitoring_rule" in done.error


def test_if_the_approval_request_cannot_be_sent_nothing_is_filed_and_the_next_proposal_asks_again() -> None:
    notifier = DownOnce()
    h = Harness(notifier=notifier)

    with pytest.raises(NotificationFailed):
        h.rent()
    assert h.service.run_approved() == [] and h.store.list() == []

    proposal = h.rent()
    assert proposal.status == "pending"
    assert [n.action_ids for n in notifier.sent] == [[proposal.id]]


def test_a_rejection_asks_nothing_more_and_the_incident_follows_the_proposal() -> None:
    h = Harness()
    proposal = h.service.propose(STOP, "idle for an hour", incident_id="inc-7")

    h.service.reject(proposal.id)

    assert proposal.incident_id == "inc-7"
    assert [(n.incident_id, n.action_ids) for n in h.notifier.sent] == [("inc-7", [proposal.id])]


class SlowReads(InMemoryActionStore):
    """Each read waits for a second reader, so two callers that don't take turns both read before either
    writes. Callers that take turns break the barrier and go on one at a time."""

    def __init__(self) -> None:
        super().__init__()
        self.barrier = threading.Barrier(2, timeout=0.2)

    def get(self, proposal_id: str) -> ActionProposal | None:
        found = super().get(proposal_id)
        try:
            self.barrier.wait()
        except threading.BrokenBarrierError:
            pass
        return found


def test_two_people_tapping_approve_and_reject_at_once_get_one_decision() -> None:
    store = SlowReads()
    service = ActionService(store, RecordingNotifier(), {}, FakeClock())
    proposal = service.propose(STOP, "idle")

    def tap(decide: str) -> str:
        try:
            return (service.approve if decide == "approve" else service.reject)(proposal.id).status
        except NotPending:
            return "refused"

    with ThreadPoolExecutor(2) as pool:
        outcomes = sorted(pool.map(tap, ["approve", "reject"]))

    [stored] = store.list()
    assert outcomes == sorted([stored.status, "refused"])  # one decision won, and it is the one kept


def test_every_kind_of_action_has_exactly_one_params_model() -> None:
    models = get_args(get_args(Action)[0])
    assert sorted(m.model_fields["kind"].default for m in models) == sorted(get_args(ActionKind))


def test_params_are_checked_when_the_action_is_built() -> None:
    with pytest.raises(ValidationError):
        ChangeJobImportance(job_id="j-1", importance=99)


def test_without_a_key_the_same_action_for_the_same_incident_is_filed_once() -> None:
    h = Harness()

    first = h.service.propose(STOP, "idle", incident_id="inc-1")
    again = h.service.propose(STOP, "still idle", incident_id="inc-1")
    other_incident = h.service.propose(STOP, "idle", incident_id="inc-2")
    other_node = h.service.propose(StopNode(node_id="cloud-2"), "idle", incident_id="inc-1")

    assert again == first
    assert len({first.id, other_incident.id, other_node.id}) == 3


def test_a_stored_proposal_keeps_its_typed_action() -> None:
    h = Harness()
    proposal = h.rent()

    [stored] = h.store.list()
    assert stored.action == RENT and stored.kind == "provision_node"
    assert ActionProposal.model_validate_json(proposal.model_dump_json()) == proposal


def test_proposals_are_listed_oldest_first_and_filtered_by_status() -> None:
    h = Harness()
    clock = FakeClock()
    h.service = ActionService(h.store, h.notifier, {}, clock)
    rent = h.rent()
    clock.advance(1)
    stop = h.service.propose(STOP, "idle")
    h.service.approve(stop.id)

    assert [p.id for p in h.service.proposals()] == [rent.id, stop.id]
    assert [p.id for p in h.service.proposals("approved")] == [stop.id]
    assert h.service.proposals("rejected") == []
