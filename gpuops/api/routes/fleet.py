from fastapi import APIRouter

from gpuops.api.schemas import NodeView

router = APIRouter(prefix="/api/fleet", tags=["fleet"])


@router.get("")
def list_nodes() -> list[NodeView]:
    """Declared nodes and rented cloud nodes, with their GPUs' latest measurements."""
    raise NotImplementedError
