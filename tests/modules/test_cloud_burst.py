"""Cloud burst: the cheapest cloud GPU a job fits on, within the job's and the fleet's limits, rented only once
a person approved it."""

import pytest

from gpuops.actions.service import ActionService
from gpuops.domain.actions import ActionProposal, ProvisionNode
from gpuops.domain.fleet import CloudConfig, CloudOffer, CloudProviderConfig, GpuModel, GpuOffer, GpuRequirement, Node
from gpuops.domain.jobs import JobSpec
from gpuops.fleet.cloud.burst import CloudBurst, OfferUnavailable, OverCloudLimits
from gpuops.fleet.cloud.simulated import SimulatedProvider
from tests.fakes import FakeClock, InMemoryActionStore, InMemoryNodeStore, RecordingNotifier

CATALOG = {
    "rtx-4090": GpuModel(name="NVIDIA GeForce RTX 4090", vram_gb=24, power_limit_w=450),
    "a100-80gb": GpuModel(name="NVIDIA A100 80GB", vram_gb=80, power_limit_w=400),
}
OFFERS = [
    GpuOffer(model="rtx-4090", gpus=1, cost_per_hour=0.7),
    GpuOffer(model="a100-80gb", gpus=1, cost_per_hour=1.6),
    GpuOffer(model="a100-80gb", gpus=2, cost_per_hour=3.2),
]


class OtherCloud(SimulatedProvider):
    name = "other"


class DownCloud(SimulatedProvider):
    """A provider whose API is unreachable."""

    name = "down"

    def offers(self, requirement: GpuRequirement) -> list[CloudOffer]:
        raise ConnectionError("provider API timed out")


def burst(
    max_nodes: int = 2,
    max_cost_per_hour: float = 5.0,
    allowed_models: list[str] | None = None,
    extra: list[SimulatedProvider] | None = None,
    settings: dict[str, CloudProviderConfig] | None = None,
) -> CloudBurst:
    providers = [SimulatedProvider(OFFERS, CATALOG), *(extra or [])]
    config = CloudConfig(
        max_nodes=max_nodes,
        max_cost_per_hour=max_cost_per_hour,
        idle_stop_minutes=15,
        providers={"simulated": CloudProviderConfig(allowed_models=allowed_models or [])} | (settings or {}),
    )
    return CloudBurst({p.name: p for p in providers}, config, InMemoryNodeStore())


def job(vram_gb: float, gpus: int = 1, allow_cloud: bool = True, cap: float | None = None) -> JobSpec:
    return JobSpec(
        name="finetune",
        command=["python", "train.py"],
        estimated_vram_gb=vram_gb,
        gpus=gpus,
        allow_cloud=allow_cloud,
        max_cost_per_hour=cap,
    )


def rent(b: CloudBurst, offer: CloudOffer) -> Node:
    return b.provision(offer.provider, offer.offer_id)


def offer_for(b: CloudBurst, spec: JobSpec) -> CloudOffer:
    offer = b.cheapest_offer(spec)
    assert offer is not None
    return offer


def test_the_cheapest_offer_that_holds_the_job_is_picked() -> None:
    offer = offer_for(burst(), job(40))

    assert (offer.model, offer.gpus, offer.cost_per_hour, offer.provider) == ("a100-80gb", 1, 1.6, "simulated")
    assert offer_for(burst(), job(10)).model == "rtx-4090"
    assert offer_for(burst(), job(40, gpus=2)).gpus == 2


def test_no_offer_without_cloud_permission_or_over_a_limit() -> None:
    assert burst().cheapest_offer(job(40, allow_cloud=False)) is None
    assert burst().cheapest_offer(job(40, cap=1.0)) is None  # the job's own cost cap
    assert burst().cheapest_offer(job(500)) is None  # no GPU that big
    assert burst(max_cost_per_hour=1.0).cheapest_offer(job(40)) is None  # the fleet's cost cap
    assert burst(allowed_models=["rtx-4090"]).cheapest_offer(job(40)) is None


def test_rented_nodes_count_against_the_fleet_limits() -> None:
    b = burst(max_nodes=1)
    rent(b, offer_for(b, job(40)))
    assert b.cheapest_offer(job(40)) is None  # max_nodes reached

    b = burst(max_cost_per_hour=2.0)
    rent(b, offer_for(b, job(40)))
    assert b.cheapest_offer(job(40)) is None  # 1.6 + 1.6 is over 2.0
    assert b.cheapest_offer(job(10)) is None  # 1.6 + 0.7 too


def test_a_stopped_node_no_longer_counts() -> None:
    b = burst(max_nodes=1)
    node = rent(b, offer_for(b, job(40)))

    assert b.stop(node.id).status == "stopped"
    assert b.cheapest_offer(job(40)) is not None


def test_renting_past_the_fleet_limits_is_refused_even_with_an_offer_in_hand() -> None:
    """Two offers picked while nothing was rented, both approved: only the first fits."""
    b = burst(max_nodes=1)
    first, second = offer_for(b, job(40)), offer_for(b, job(10))

    rent(b, first)
    with pytest.raises(OverCloudLimits):
        rent(b, second)

    b = burst(max_cost_per_hour=2.0)
    first, second = offer_for(b, job(40)), offer_for(b, job(10))
    rent(b, first)
    with pytest.raises(OverCloudLimits):
        rent(b, second)  # 1.6 + 0.7 is over 2.0


def test_could_hold_tells_waiting_from_rejecting() -> None:
    b = burst(max_nodes=1)
    rent(b, offer_for(b, job(40)))

    assert b.cheapest_offer(job(40)) is None
    assert b.could_hold(job(40))  # once the rented node stops
    assert not b.could_hold(job(40, allow_cloud=False))
    assert not b.could_hold(job(40, cap=1.0))
    assert not b.could_hold(job(500))
    assert not burst(max_cost_per_hour=1.0).could_hold(job(40))  # over the fleet's cap even with nothing rented


def test_the_cheapest_offer_is_picked_across_enabled_providers() -> None:
    cheap = [GpuOffer(model="a100-80gb", gpus=1, cost_per_hour=1.1)]

    assert offer_for(burst(extra=[OtherCloud(cheap, CATALOG)]), job(40)).provider == "other"
    disabled = {"other": CloudProviderConfig(enabled=False)}
    assert offer_for(burst(extra=[OtherCloud(cheap, CATALOG)], settings=disabled), job(40)).provider == "simulated"


def test_a_provider_that_is_down_does_not_block_the_others() -> None:
    assert offer_for(burst(extra=[DownCloud(OFFERS, CATALOG)]), job(40)).provider == "simulated"


def test_providers_must_be_keyed_by_their_own_name() -> None:
    config = CloudConfig(max_nodes=1, max_cost_per_hour=3.0, idle_stop_minutes=15)
    with pytest.raises(ValueError):
        CloudBurst({"runpod": SimulatedProvider(OFFERS, CATALOG)}, config, InMemoryNodeStore())


def test_only_rented_nodes_can_be_stopped() -> None:
    local = Node(id="pc", kind="local", status="online", gpus=[])
    b = CloudBurst({}, CloudConfig(max_nodes=1, max_cost_per_hour=3.0, idle_stop_minutes=15), InMemoryNodeStore(local))

    with pytest.raises(KeyError):
        b.stop("never-rented")
    with pytest.raises(KeyError):
        b.stop("pc")


def test_a_job_bursts_to_cloud_only_after_approval() -> None:
    """The module end to end: an offer becomes a provision_node proposal, rented once a person approves."""
    nodes, notifier = InMemoryNodeStore(), RecordingNotifier()
    config = CloudConfig(max_nodes=1, max_cost_per_hour=3.0, idle_stop_minutes=15)
    b = CloudBurst({"simulated": SimulatedProvider(OFFERS, CATALOG)}, config, nodes)

    def provision(proposal: ActionProposal) -> None:
        assert isinstance(proposal.action, ProvisionNode)
        b.provision(proposal.action.provider, proposal.action.offer_id)

    actions = ActionService(InMemoryActionStore(), notifier, {"provision_node": provision}, FakeClock())
    offer = offer_for(b, job(60, cap=2.0))

    rental = ProvisionNode(provider=offer.provider, offer_id=offer.offer_id, job_id="job-1")
    proposal = actions.propose(rental, "no local GPU holds 60 GB")
    actions.run_approved()
    assert nodes.list() == []  # nothing rented while it waits

    actions.approve(proposal.id)
    actions.run_approved()
    actions.run_approved()

    [node] = nodes.list()
    assert (node.kind, node.status, [g.model for g in node.gpus]) == ("cloud", "provisioning", ["a100-80gb"])
    assert [n.action_ids for n in notifier.sent] == [[proposal.id]]


def test_listed_offers_stay_within_the_fleets_rules() -> None:
    need = GpuRequirement(min_vram_gb=10)
    assert [o.cost_per_hour for o in burst().offers(need)] == [0.7, 1.6, 3.2]
    assert {o.model for o in burst(allowed_models=["rtx-4090"]).offers(need)} == {"rtx-4090"}
    assert [o.cost_per_hour for o in burst(max_cost_per_hour=2.0).offers(need)] == [0.7, 1.6]
    cheap = [GpuOffer(model="a100-80gb", gpus=1, cost_per_hour=1.1)]
    disabled = {"other": CloudProviderConfig(enabled=False)}
    assert {o.provider for o in burst(extra=[OtherCloud(cheap, CATALOG)], settings=disabled).offers(need)} == {
        "simulated"
    }

    b = burst(max_nodes=1)
    rent(b, offer_for(b, job(40)))
    assert b.offers(need) == []  # max_nodes reached


def test_only_a_listed_and_allowed_offer_can_be_rented() -> None:
    b = burst(allowed_models=["rtx-4090"])
    with pytest.raises(OfferUnavailable):
        b.provision("simulated", "no-such-offer")
    with pytest.raises(OfferUnavailable):
        b.provision("simulated", "a100-80gb-x1-1")  # listed by the provider, but not an allowed model
    with pytest.raises(OfferUnavailable):
        b.provision("nobody", "rtx-4090-x1-0")
    assert rent(b, offer_for(b, job(10))).status == "provisioning"
