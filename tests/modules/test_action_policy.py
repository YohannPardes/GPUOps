"""The action policy: what needs a person's approval is decided by the kind of action alone."""

from typing import get_args

import pytest

from gpuops.actions.policy import permission_for
from gpuops.domain.actions import ActionKind, Permission

# Anything that stops work, reorders it or spends money waits for a person.
NEEDS_APPROVAL = ["cancel_job", "move_job", "change_job_importance", "provision_node", "stop_node"]


@pytest.mark.parametrize("kind", NEEDS_APPROVAL)
def test_actions_that_stop_work_or_spend_money_need_approval(kind: ActionKind) -> None:
    assert permission_for(kind) == "approval"


@pytest.mark.parametrize("kind", [k for k in get_args(ActionKind) if k not in NEEDS_APPROVAL])
def test_the_other_actions_run_without_approval(kind: ActionKind) -> None:
    assert permission_for(kind) in get_args(Permission)
    assert permission_for(kind) != "approval"
