"""Cloud burst: rent a cloud GPU for a job no local GPU can hold, within the job's and the fleet's limits.
It only picks and rents: renting happens after an approved provision_node action."""

from collections.abc import Mapping

from gpuops.domain.fleet import CloudConfig, CloudOffer, CloudProviderConfig, GpuRequirement, Node
from gpuops.domain.jobs import JobSpec
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.storage.base import NodeStore


class OverCloudLimits(Exception):
    """Renting this offer would go over max_nodes or max_cost_per_hour."""


class CloudBurst:
    def __init__(self, providers: Mapping[str, CloudProvider], config: CloudConfig, nodes: NodeStore) -> None:
        self._providers = providers
        self._config = config  # the cloud section of fleet.yaml
        self._nodes = nodes

    def cheapest_offer(self, spec: JobSpec) -> CloudOffer | None:
        """The cheapest offer of an enabled provider that holds the job (VRAM per GPU, GPU count, allowed
        models, the job's cost cap) and keeps rented nodes within max_nodes and max_cost_per_hour.
        None when the job doesn't allow cloud or nothing fits."""
        rented = [n for n in self._nodes.list() if n.kind == "cloud" and n.status != "stopped"]
        budget_left = self._config.max_cost_per_hour - sum(n.cost_per_hour for n in rented)
        if not spec.allow_cloud or len(rented) >= self._config.max_nodes:
            return None
        cap = budget_left if spec.max_cost_per_hour is None else min(budget_left, spec.max_cost_per_hour)
        offers = []
        for name, provider in self._providers.items():
            settings = self._config.providers.get(name, CloudProviderConfig())
            if settings.enabled:
                need = GpuRequirement(
                    min_vram_gb=spec.estimated_vram_gb,
                    gpus=spec.gpus,
                    models=settings.allowed_models,
                    max_cost_per_hour=cap,
                )
                offers += provider.offers(need)
        return min(offers, key=lambda o: o.cost_per_hour, default=None)

    def could_hold(self, spec: JobSpec) -> bool:
        """Whether some enabled provider could ever take the job within its own limits, whatever is rented now.
        False means waiting won't help: reject the job. True with no cheapest_offer means wait for a node to stop."""
        raise NotImplementedError

    def provision(self, offer: CloudOffer) -> Node:
        """Rent the offer from its provider and record the node, "provisioning" until its agent reports."""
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
