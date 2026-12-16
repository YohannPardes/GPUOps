"""Proposed actions and their approval. Telegram's Approve/Reject buttons end up here too."""

from fastapi import APIRouter

from gpuops.api.services import Svc
from gpuops.domain.actions import ActionProposal, ApprovalStatus

router = APIRouter(prefix="/api/actions", tags=["actions"])


@router.get("")
def list_actions(services: Svc, status: ApprovalStatus | None = None) -> list[ActionProposal]:
    return services.actions.proposals(status)


@router.post("/{action_id}/approve")
def approve(action_id: str, services: Svc) -> ActionProposal:
    """409 unless the action is pending. It runs on the next cycle, at most once."""
    return services.actions.approve(action_id)


@router.post("/{action_id}/reject")
def reject(action_id: str, services: Svc) -> ActionProposal:
    """409 unless the action is pending."""
    return services.actions.reject(action_id)
