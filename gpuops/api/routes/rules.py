from fastapi import APIRouter, status

from gpuops.api.schemas import FromText
from gpuops.api.services import Svc
from gpuops.domain.monitoring import MonitoringRule

router = APIRouter(prefix="/api/rules", tags=["rules"])


@router.get("")
def list_rules(services: Svc) -> list[MonitoringRule]:
    """Built-in and user rules."""
    return services.rules.list()


@router.post("/from-text", status_code=status.HTTP_201_CREATED)
def create_from_text(request: FromText, services: Svc) -> MonitoringRule:
    """The LLM drafts a RuleDraft once; 422 if the draft doesn't validate, and nothing is saved."""
    return services.rules.add(services.agent.draft_rule(request.text))


@router.delete("/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_rule(rule_id: str, services: Svc) -> None:
    """404 if unknown, 409 for a built-in rule."""
    services.rules.delete(rule_id)
