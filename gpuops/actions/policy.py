"""Which permission each kind of action needs. Only the kind decides: never what the agent claims."""

from gpuops.domain.actions import ActionKind, Permission


def permission_for(kind: ActionKind) -> Permission:
    """Whether a person must approve this kind of action before it runs."""
    raise NotImplementedError
