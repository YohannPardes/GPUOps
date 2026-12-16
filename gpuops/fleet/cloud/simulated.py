"""A cloud provider that rents imaginary machines instantly. For demos and evaluation: costs nothing."""

from gpuops.domain.fleet import CloudOffer, Gpu, GpuModel, GpuOffer, GpuRequirement, Node
from gpuops.fleet.cloud.base import CloudProvider


class SimulatedProvider(CloudProvider):
    """Lists the offers given (fleet.yaml's simulated offers) and keeps rented nodes in memory only."""

    name = "simulated"

    def __init__(self, offers: list[GpuOffer], catalog: dict[str, GpuModel]) -> None:
        self._offers = offers
        self._catalog = catalog  # the fleet.yaml GPU models, for VRAM
        self._nodes: dict[str, Node] = {}
        self._rented = 0  # never reused, so every node gets its own id

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        r = requirement
        fits = [
            o
            for o in self._listing()
            if self._catalog[o.model].vram_gb >= r.min_vram_gb
            and o.gpus >= r.gpus
            and (not r.models or o.model in r.models)
            and (r.max_cost_per_hour is None or o.cost_per_hour <= r.max_cost_per_hour)
        ]
        return sorted(fits, key=lambda o: o.cost_per_hour)

    def offer(self, offer_id: str) -> CloudOffer | None:
        return next((o for o in self._listing() if o.offer_id == offer_id), None)

    def _listing(self) -> list[CloudOffer]:
        # the position in the list keeps ids unique when two offers share a model and GPU count
        return [
            CloudOffer(**o.model_dump(), provider=self.name, offer_id=f"{o.model}-x{o.gpus}-{i}")
            for i, o in enumerate(self._offers)
        ]

    def provision(self, offer: CloudOffer) -> Node:
        self._rented += 1
        node = Node(
            id=f"{self.name}-{self._rented}",
            kind="cloud",
            provider=self.name,
            cost_per_hour=offer.cost_per_hour,
            status="provisioning",
            gpus=[Gpu(index=i, model=offer.model) for i in range(offer.gpus)],
        )
        self._nodes[node.id] = node
        return node

    def nodes(self) -> list[Node]:
        return list(self._nodes.values())

    def stop(self, node_id: str) -> None:
        self._nodes[node_id] = self._nodes[node_id].model_copy(update={"status": "stopped"})

    def terminate(self, node_id: str) -> None:
        del self._nodes[node_id]
