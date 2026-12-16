"""The action service: the policy decides what waits for a person, and every proposal runs at most once."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from gpuops.actions.service import ActionNotFound, ActionService, NotPending
from gpuops.domain.actions import ActionKind, ActionProposal
from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed
from tests.fakes import FakeClock, InMemoryActionStore, RecordingNotifier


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
        return self.service.propose("provision_node", {"model": "a100-80gb"}, "too big for local GPUs", key)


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

    proposal = h.service.propose("send_notification", {"text": "hi"}, "the agent wants to say hi", "note:1")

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
    h.service.propose("create_monitoring_rule", {"text": "vram > 90%"}, "the admin asked", "rule:1")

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
    proposal = h.service.propose("stop_node", {"node_id": "cloud-1"}, "idle for an hour", "stop:cloud-1", "inc-7")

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
    proposal = service.propose("stop_node", {"node_id": "cloud-1"}, "idle", "stop:cloud-1")

    def tap(decide: str) -> str:
        try:
            return (service.approve if decide == "approve" else service.reject)(proposal.id).status
        except NotPending:
            return "refused"

    with ThreadPoolExecutor(2) as pool:
        outcomes = sorted(pool.map(tap, ["approve", "reject"]))

    [stored] = store.list()
    assert outcomes == sorted([stored.status, "refused"])  # one decision won, and it is the one kept
