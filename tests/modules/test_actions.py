"""The action service: the policy decides what waits for a person, and every proposal runs at most once."""

import pytest

from gpuops.actions.service import ActionNotFound, ActionService, NotPending
from gpuops.domain.actions import ActionKind, ActionProposal
from tests.fakes import FakeClock, InMemoryActionStore, RecordingNotifier


class Harness:
    def __init__(self, failing: bool = False) -> None:
        self.notifier = RecordingNotifier()
        self.ran: list[ActionProposal] = []

        def handler(proposal: ActionProposal) -> None:
            if failing:
                raise RuntimeError("the provider said no")
            self.ran.append(proposal)

        kinds: list[ActionKind] = ["provision_node", "send_notification"]
        self.service = ActionService(InMemoryActionStore(), self.notifier, dict.fromkeys(kinds, handler), FakeClock())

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


def test_a_failing_action_is_marked_failed_and_not_retried() -> None:
    h = Harness(failing=True)
    proposal = h.rent()
    h.service.approve(proposal.id)

    assert [p.status for p in h.service.run_approved()] == ["failed"]
    assert h.service.run_approved() == []
