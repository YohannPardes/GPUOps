"""Which permission each kind of action needs. Only the kind decides: never what the agent claims."""

from gpuops.domain.actions import ActionKind, Permission

# Anything that stops work, reorders it or spends money waits for a person.
NEEDS_APPROVAL: frozenset[ActionKind] = frozenset(
    {"cancel_job", "move_job", "change_job_importance", "provision_node", "stop_node"}
)


def permission_for(kind: ActionKind) -> Permission:
    """Whether a person must approve this kind of action before it runs."""
    return "approval" if kind in NEEDS_APPROVAL else "auto"
