from fastapi import APIRouter

from gpuops.api.services import Svc
from gpuops.domain.fleet import NodeView

router = APIRouter(prefix="/api/fleet", tags=["fleet"])


@router.get("")
def list_nodes(services: Svc) -> list[NodeView]:
    """Declared nodes and rented cloud nodes, with their GPUs' latest measurements."""
    return services.fleet.views()
