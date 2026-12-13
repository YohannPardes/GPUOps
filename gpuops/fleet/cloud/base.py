"""Cloud GPU providers. Every call that costs money is made only after an approved ActionProposal."""

from abc import ABC, abstractmethod

from gpuops.domain.fleet import CloudOffer, GpuRequirement, Node


class CloudProvider(ABC):
    name: str

    @abstractmethod
    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        """Available machines that meet the requirement, cheapest first."""

    @abstractmethod
    def provision(self, offer: CloudOffer) -> Node:
        """Rent the machine; it starts the node agent and comes online on its own."""

    @abstractmethod
    def stop(self, node_id: str) -> None:
        """Stop billing for compute; the node can be started again."""

    @abstractmethod
    def terminate(self, node_id: str) -> None:
        """Release the machine for good."""
