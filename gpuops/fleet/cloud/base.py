"""Cloud GPU providers. Every call that costs money is made only after an approved ActionProposal."""

from abc import ABC, abstractmethod

from gpuops.domain.fleet import CloudOffer, GpuRequirement, Node


class CloudProvider(ABC):
    name: str

    @abstractmethod
    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        """Available machines that meet the requirement (VRAM, GPU count, models, cost cap), cheapest first."""

    @abstractmethod
    def offer(self, offer_id: str) -> CloudOffer | None:
        """One of its offers, as listed right now, or None if it is gone."""

    @abstractmethod
    def provision(self, offer: CloudOffer) -> Node:
        """Rent the machine. It comes back "provisioning" and goes online once its node agent reports."""

    @abstractmethod
    def nodes(self) -> list[Node]:
        """Machines currently rented from this provider, stopped ones included. Used to reconcile after a restart."""

    @abstractmethod
    def stop(self, node_id: str) -> None:
        """Stop billing for compute; the node can be started again. KeyError if unknown."""

    @abstractmethod
    def terminate(self, node_id: str) -> None:
        """Release the machine for good; it no longer appears in nodes(). KeyError if unknown."""
