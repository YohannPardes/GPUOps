"""Remembers a provider's offers for a short while, so a tick that asks for every queued job doesn't call a
remote API each time. Wraps any CloudProvider and is one itself."""

from collections.abc import Callable
from datetime import datetime

from gpuops.domain.fleet import CloudOffer, GpuRequirement, Node
from gpuops.fleet.cloud.base import CloudProvider


class CachedProvider(CloudProvider):
    """Caches offers per requirement for ttl_s seconds; everything else goes straight to the inner provider."""

    def __init__(self, inner: CloudProvider, ttl_s: float, clock: Callable[[], datetime]) -> None:
        self.name = inner.name
        self._inner = inner
        self._ttl_s = ttl_s
        self._clock = clock
        self._cache: dict[str, tuple[datetime, list[CloudOffer]]] = {}  # requirement as JSON -> (asked at, offers)

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        """The inner provider's offers, asked again once ttl_s has passed or after a rental."""
        key, now = requirement.model_dump_json(), self._clock()
        hit = self._cache.get(key)
        if hit is None or (now - hit[0]).total_seconds() > self._ttl_s:
            hit = self._cache[key] = (now, self._inner.offers(requirement))
        return hit[1]

    def offer(self, offer_id: str) -> CloudOffer | None:
        """Always asked of the inner provider: it is checked right before renting, so it must be current."""
        return self._inner.offer(offer_id)

    def provision(self, offer: CloudOffer) -> Node:
        self._cache.clear()
        return self._inner.provision(offer)

    def nodes(self) -> list[Node]:
        return self._inner.nodes()

    def stop(self, node_id: str) -> None:
        self._inner.stop(node_id)

    def terminate(self, node_id: str) -> None:
        self._inner.terminate(node_id)
