"""Cloud burst: rent a cloud GPU for a job no local GPU can hold, within the job's and the fleet's limits.
It only picks and rents: renting happens after an approved provision_node action."""

from collections.abc import Mapping

from gpuops.domain.fleet import CloudConfig, CloudOffer, Node
from gpuops.domain.jobs import JobSpec
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.storage.base import NodeStore


class CloudBurst:
    def __init__(self, providers: Mapping[str, CloudProvider], config: CloudConfig, nodes: NodeStore) -> None:
        self._providers = providers
        self._config = config  # the cloud section of fleet.yaml
        self._nodes = nodes

    def cheapest_offer(self, spec: JobSpec) -> CloudOffer | None:
        """The cheapest offer of an enabled provider that holds the job (VRAM per GPU, GPU count, allowed
        models, the job's cost cap) and keeps rented nodes within max_nodes and max_cost_per_hour.
        None when the job doesn't allow cloud or nothing fits."""
        raise NotImplementedError

    def provision(self, offer: CloudOffer) -> Node:
        """Rent the offer from its provider and record the node, "provisioning" until its agent reports."""
        raise NotImplementedError

    def stop(self, node_id: str) -> Node:
        """Stop a rented node's billing and record it "stopped". KeyError if it isn't a rented node."""
        raise NotImplementedError
