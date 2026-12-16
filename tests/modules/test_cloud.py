"""The CloudProvider contract. Every provider must pass it: the simulated one here, RunPod later behind the
`integration` marker (it rents real machines)."""

from collections.abc import Callable

import pytest

from gpuops.domain.fleet import CloudOffer, GpuModel, GpuOffer, GpuRequirement
from gpuops.fleet.cloud.base import CloudProvider
from gpuops.fleet.cloud.cached import CachedProvider
from gpuops.fleet.cloud.simulated import SimulatedProvider
from tests.fakes import FakeClock

CATALOG = {
    "rtx-4090": GpuModel(name="NVIDIA GeForce RTX 4090", vram_gb=24, power_limit_w=450),
    "a100-80gb": GpuModel(name="NVIDIA A100 80GB", vram_gb=80, power_limit_w=400),
}
OFFERS = [
    GpuOffer(model="a100-80gb", gpus=2, cost_per_hour=3.2),
    GpuOffer(model="rtx-4090", gpus=1, cost_per_hour=0.7),
    GpuOffer(model="a100-80gb", gpus=1, cost_per_hour=1.6),
    GpuOffer(model="a100-80gb", gpus=1, cost_per_hour=1.9),  # same machine, another price
]


def simulated() -> CloudProvider:
    return SimulatedProvider(OFFERS, CATALOG)


def cached() -> CloudProvider:
    return CachedProvider(simulated(), ttl_s=60, clock=FakeClock())


@pytest.fixture(params=[simulated, cached], ids=["simulated", "cached"])
def provider(request: pytest.FixtureRequest) -> CloudProvider:
    make: Callable[[], CloudProvider] = request.param
    return make()


def test_offers_meet_the_requirement_and_come_cheapest_first(provider: CloudProvider) -> None:
    offers = provider.offers(GpuRequirement(min_vram_gb=40))

    assert offers
    assert all(CATALOG[o.model].vram_gb >= 40 for o in offers)
    assert [o.cost_per_hour for o in offers] == sorted(o.cost_per_hour for o in offers)
    assert all(o.provider == provider.name for o in offers)


def test_offers_respect_gpu_count_models_and_cost_cap(provider: CloudProvider) -> None:
    assert all(o.gpus >= 2 for o in provider.offers(GpuRequirement(min_vram_gb=10, gpus=2)))
    assert {o.model for o in provider.offers(GpuRequirement(min_vram_gb=10, models=["rtx-4090"]))} == {"rtx-4090"}
    assert all(o.cost_per_hour <= 1.0 for o in provider.offers(GpuRequirement(min_vram_gb=10, max_cost_per_hour=1.0)))
    assert provider.offers(GpuRequirement(min_vram_gb=500)) == []


def test_an_offer_can_be_found_again_by_its_id(provider: CloudProvider) -> None:
    listed = provider.offers(GpuRequirement(min_vram_gb=10))

    assert [provider.offer(o.offer_id) for o in listed] == listed
    assert provider.offer("no-such-offer") is None


def test_every_offer_has_its_own_id(provider: CloudProvider) -> None:
    ids = [o.offer_id for o in provider.offers(GpuRequirement(min_vram_gb=10))]
    assert len(ids) == len(set(ids))


def test_a_provisioned_node_matches_its_offer_and_waits_for_its_agent(provider: CloudProvider) -> None:
    offer = provider.offers(GpuRequirement(min_vram_gb=40, gpus=2))[0]

    node = provider.provision(offer)

    assert node.kind == "cloud"
    assert node.provider == provider.name
    assert node.status == "provisioning"  # online once its node agent reports
    assert node.cost_per_hour == offer.cost_per_hour
    assert [g.model for g in node.gpus] == [offer.model] * offer.gpus
    assert [g.index for g in node.gpus] == list(range(offer.gpus))
    assert [n.id for n in provider.nodes()] == [node.id]


def test_every_rented_node_gets_its_own_id(provider: CloudProvider) -> None:
    offer = provider.offers(GpuRequirement(min_vram_gb=10))[0]
    first, second = provider.provision(offer), provider.provision(offer)
    assert first.id != second.id
    assert {n.id for n in provider.nodes()} == {first.id, second.id}


def test_stop_keeps_the_node_and_terminate_releases_it(provider: CloudProvider) -> None:
    node = provider.provision(provider.offers(GpuRequirement(min_vram_gb=10))[0])

    provider.stop(node.id)
    assert [n.status for n in provider.nodes()] == ["stopped"]

    provider.terminate(node.id)
    assert provider.nodes() == []


def test_unknown_nodes_are_refused(provider: CloudProvider) -> None:
    with pytest.raises(KeyError):
        provider.stop("never-rented")
    with pytest.raises(KeyError):
        provider.terminate("never-rented")


class CountingProvider(SimulatedProvider):
    def __init__(self) -> None:
        super().__init__(OFFERS, CATALOG)
        self.asked = 0

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        self.asked += 1
        return super().offers(requirement)


def test_cached_offers_are_asked_again_only_after_the_ttl_or_a_rental() -> None:
    inner, clock = CountingProvider(), FakeClock()
    provider = CachedProvider(inner, ttl_s=60, clock=clock)
    need = GpuRequirement(min_vram_gb=40)

    first = provider.offers(need)
    assert provider.offers(need) == first
    assert inner.asked == 1

    provider.offers(GpuRequirement(min_vram_gb=10))  # another requirement is asked for itself
    assert inner.asked == 2

    clock.advance(61)
    provider.offers(need)
    assert inner.asked == 3

    provider.provision(first[0])  # a rental can change what's left
    provider.offers(need)
    assert inner.asked == 4
