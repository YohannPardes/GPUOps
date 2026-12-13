"""Which permission each kind of action needs. Only the kind decides: never what the agent claims."""

from gpuops.domain.actions import ActionKind, Permission


def permission_for(kind: ActionKind) -> Permission:
    """ "approval" means a person must approve it before it runs."""
    raise NotImplementedError
