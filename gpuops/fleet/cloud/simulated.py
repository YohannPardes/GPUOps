"""A cloud provider that rents imaginary machines instantly. For demos and evaluation: costs nothing."""

from collections.abc import Callable
from datetime import datetime

from gpuops.domain.fleet import CloudOffer, GpuModel, GpuRequirement, Node, SimulatedOffer
from gpuops.fleet.cloud.base import CloudProvider


class SimulatedProvider(CloudProvider):
    name = "simulated"

    def __init__(
        self, offers: list[SimulatedOffer], catalog: dict[str, GpuModel], clock: Callable[[], datetime]
    ) -> None:
        self._offers = offers
        self._catalog = catalog  # the fleet.yaml GPU models, for VRAM
        self._clock = clock

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        raise NotImplementedError

    def provision(self, offer: CloudOffer) -> Node:
        raise NotImplementedError

    def nodes(self) -> list[Node]:
        raise NotImplementedError

    def stop(self, node_id: str) -> None:
        raise NotImplementedError

    def terminate(self, node_id: str) -> None:
        raise NotImplementedError
