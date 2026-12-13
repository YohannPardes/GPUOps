from fastapi import APIRouter, status

from gpuops.api.schemas import FromText
from gpuops.domain.monitoring import MonitoringRule

router = APIRouter(prefix="/api/rules", tags=["rules"])


@router.get("")
def list_rules() -> list[MonitoringRule]:
    """Built-in and user rules."""
    raise NotImplementedError


@router.post("/from-text", status_code=status.HTTP_201_CREATED)
def create_from_text(request: FromText) -> MonitoringRule:
    """The LLM drafts a RuleDraft once; 422 if the draft doesn't validate, and nothing is saved."""
    raise NotImplementedError


@router.delete("/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_rule(rule_id: str) -> None:
    """404 if unknown, 409 for a built-in rule."""
    raise NotImplementedError
