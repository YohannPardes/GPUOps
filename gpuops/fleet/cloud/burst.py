"""Cloud burst: rent a cloud GPU for a job no local GPU can hold, within the job's and the fleet's limits.
It only picks and rents: renting happens after an approved provision_node action."""

import logging
from collections.abc import Mapping

from gpuops.domain.fleet import CloudConfig, CloudOffer, CloudProviderConfig, GpuRequirement, Node
from gpuops.domain.jobs import JobSpec
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.storage.base import NodeStore

log = logging.getLogger(__name__)


class OverCloudLimits(Exception):
    """Renting this offer would go over max_nodes or max_cost_per_hour."""


class OfferUnavailable(LookupError):
    """The offer is gone, or its provider or GPU model isn't allowed by fleet.yaml."""


class CloudBurst:
    """Picks offers within the fleet's cloud limits, rents them and stops them, keeping the NodeStore in step."""

    def __init__(self, providers: Mapping[str, CloudProvider], config: CloudConfig, nodes: NodeStore) -> None:
        """providers is keyed by each provider's name: offers and nodes find their provider by it."""
        if wrong := [key for key, p in providers.items() if key != p.name]:
            raise ValueError(f"providers not keyed by their name: {wrong}")
        self._providers = providers
        self._config = config  # the cloud section of fleet.yaml
        self._nodes = nodes

    def cheapest_offer(self, spec: JobSpec) -> CloudOffer | None:
        """The cheapest offer of an enabled provider that holds the job (VRAM per GPU, GPU count, allowed
        models, the job's cost cap) and keeps rented nodes within max_nodes and max_cost_per_hour.
        None when the job doesn't allow cloud or nothing fits."""
        if not spec.allow_cloud:
            return None
        rented = self._rented()
        if len(rented) >= self._config.max_nodes:
            return None
        return self._cheapest(spec, self._config.max_cost_per_hour - sum(n.cost_per_hour for n in rented))

    def could_hold(self, spec: JobSpec) -> bool:
        """Whether some enabled provider could ever take the job within its own limits, whatever is rented now.
        False means waiting won't help: reject the job. True with no cheapest_offer means wait for a node to stop."""
        return (
            spec.allow_cloud
            and self._config.max_nodes > 0
            and self._cheapest(spec, self._config.max_cost_per_hour) is not None
        )

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        """What could be rented now within fleet.yaml: enabled providers, their allowed models, the room left under
        max_nodes and max_cost_per_hour. Cheapest first; empty when nothing more may be rented."""
        rented = self._rented()
        if len(rented) >= self._config.max_nodes:
            return []
        budget = self._config.max_cost_per_hour - sum(n.cost_per_hour for n in rented)
        cap = budget if requirement.max_cost_per_hour is None else min(budget, requirement.max_cost_per_hour)
        return self._listed(requirement.model_copy(update={"max_cost_per_hour": cap}))

    def provision(self, provider: str, offer_id: str) -> Node:
        """Rent an offer, found again by its id so its current price is the one checked, and record the node,
        "provisioning" until its agent reports. OfferUnavailable if it is gone or not allowed, OverCloudLimits if
        the nodes rented since it was picked leave no room for it."""
        source = self._providers.get(provider)
        settings = self._config.providers.get(provider, CloudProviderConfig())
        offer = source.offer(offer_id) if source and settings.enabled else None
        if offer is None or (settings.allowed_models and offer.model not in settings.allowed_models):
            raise OfferUnavailable(f"{provider}/{offer_id}")
        return self._rent(offer)

    def _rent(self, offer: CloudOffer) -> Node:
        rented = self._rented()
        spent = sum(n.cost_per_hour for n in rented)
        if len(rented) >= self._config.max_nodes or spent + offer.cost_per_hour > self._config.max_cost_per_hour:
            raise OverCloudLimits(
                f"{len(rented)} nodes at {spent}/h rented; {offer.offer_id} costs {offer.cost_per_hour}/h"
            )
        node = self._providers[offer.provider].provision(offer)
        self._nodes.upsert(node)
        return node

    def stop(self, node_id: str) -> Node:
        """Stop a rented node's billing and record it "stopped". KeyError if it isn't a rented node."""
        node = self._nodes.get(node_id)
        if node is None or node.provider is None:
            raise KeyError(node_id)
        self._providers[node.provider].stop(node_id)
        stopped = node.model_copy(update={"status": "stopped"})
        self._nodes.upsert(stopped)
        return stopped

    def _rented(self) -> list[Node]:
        return [n for n in self._nodes.list() if n.kind == "cloud" and n.status != "stopped"]

    def _cheapest(self, spec: JobSpec, budget: float) -> CloudOffer | None:
        """The cheapest offer that holds the job, within budget and the job's own cap."""
        cap = budget if spec.max_cost_per_hour is None else min(budget, spec.max_cost_per_hour)
        offers = [
            o
            for o in self._listed(GpuRequirement(min_vram_gb=spec.estimated_vram_gb, gpus=spec.gpus))
            if o.cost_per_hour <= cap
        ]
        return offers[0] if offers else None

    def _listed(self, requirement: GpuRequirement) -> list[CloudOffer]:
        """Offers of the enabled providers in their allowed models, cheapest first, whatever is rented. A provider
        that fails is skipped, not fatal."""
        offers = []
        for name, provider in self._providers.items():
            settings = self._config.providers.get(name, CloudProviderConfig())
            allowed = settings.allowed_models
            models = [m for m in requirement.models if not allowed or m in allowed] if requirement.models else allowed
            if not settings.enabled or (requirement.models and not models):
                continue  # disabled, or every model asked for is disallowed
            try:
                offers += provider.offers(requirement.model_copy(update={"models": models}))
            except Exception:
                log.warning("cloud provider %s failed to list offers", name, exc_info=True)
        return sorted(offers, key=lambda o: o.cost_per_hour)
