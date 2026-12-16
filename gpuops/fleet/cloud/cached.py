"""Remembers a provider's offers for a short while, so a tick that asks for every queued job doesn't call a
remote API each time. Wraps any CloudProvider and is one itself."""

from collections.abc import Callable
from datetime import datetime

from gpuops.domain.fleet import CloudOffer, GpuRequirement, Node
from gpuops.fleet.cloud.base import CloudProvider


class CachedProvider(CloudProvider):
    def __init__(self, inner: CloudProvider, ttl_s: float, clock: Callable[[], datetime]) -> None:
        raise NotImplementedError

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        """The inner provider's offers, asked again once ttl_s has passed or after a rental."""
        raise NotImplementedError

    def provision(self, offer: CloudOffer) -> Node:
        raise NotImplementedError

    def nodes(self) -> list[Node]:
        raise NotImplementedError

    def stop(self, node_id: str) -> None:
        raise NotImplementedError

    def terminate(self, node_id: str) -> None:
        raise NotImplementedError
