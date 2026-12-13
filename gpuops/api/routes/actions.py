"""Proposed actions and their approval. Telegram's Approve/Reject buttons end up here too."""

from fastapi import APIRouter

from gpuops.domain.actions import ActionProposal, ApprovalStatus

router = APIRouter(prefix="/api/actions", tags=["actions"])


@router.get("")
def list_actions(status: ApprovalStatus | None = None) -> list[ActionProposal]:
    raise NotImplementedError


@router.post("/{action_id}/approve")
def approve(action_id: str) -> ActionProposal:
    """409 unless the action is pending. It runs on the next cycle, at most once."""
    raise NotImplementedError


@router.post("/{action_id}/reject")
def reject(action_id: str) -> ActionProposal:
    """409 unless the action is pending."""
    raise NotImplementedError
