"""Cloud burst: the cheapest cloud GPU a job fits on, within the job's and the fleet's limits, rented only once
a person approved it."""

from gpuops.actions.service import ActionService
from gpuops.domain.actions import ActionProposal
from gpuops.domain.fleet import CloudConfig, CloudOffer, CloudProviderConfig, GpuModel, GpuOffer
from gpuops.domain.jobs import JobSpec
from gpuops.fleet.cloud.burst import CloudBurst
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


def burst(max_nodes: int = 2, max_cost_per_hour: float = 5.0, allowed_models: list[str] | None = None) -> CloudBurst:
    config = CloudConfig(
        max_nodes=max_nodes,
        max_cost_per_hour=max_cost_per_hour,
        idle_stop_minutes=15,
        providers={"simulated": CloudProviderConfig(allowed_models=allowed_models or [], offers=OFFERS)},
    )
    providers = {"simulated": SimulatedProvider(OFFERS, CATALOG, FakeClock())}
    return CloudBurst(providers, config, InMemoryNodeStore())


def job(vram_gb: float, gpus: int = 1, allow_cloud: bool = True, cap: float | None = None) -> JobSpec:
    return JobSpec(
        name="finetune",
        command=["python", "train.py"],
        estimated_vram_gb=vram_gb,
        gpus=gpus,
        allow_cloud=allow_cloud,
        max_cost_per_hour=cap,
    )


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
    b.provision(offer_for(b, job(40)))
    assert b.cheapest_offer(job(40)) is None  # max_nodes reached

    b = burst(max_cost_per_hour=2.0)
    b.provision(offer_for(b, job(40)))
    assert b.cheapest_offer(job(40)) is None  # 1.6 + 1.6 is over 2.0
    assert b.cheapest_offer(job(10)) is None  # 1.6 + 0.7 too


def test_a_stopped_node_no_longer_counts() -> None:
    b = burst(max_nodes=1)
    node = b.provision(offer_for(b, job(40)))

    assert b.stop(node.id).status == "stopped"
    assert b.cheapest_offer(job(40)) is not None


def test_a_job_bursts_to_cloud_only_after_approval() -> None:
    """The module end to end: an offer becomes a provision_node proposal, rented once a person approves."""
    nodes, notifier = InMemoryNodeStore(), RecordingNotifier()
    config = CloudConfig(max_nodes=1, max_cost_per_hour=3.0, idle_stop_minutes=15)
    b = CloudBurst({"simulated": SimulatedProvider(OFFERS, CATALOG, FakeClock())}, config, nodes)

    def provision(proposal: ActionProposal) -> None:
        b.provision(CloudOffer.model_validate(proposal.params["offer"]))

    actions = ActionService(InMemoryActionStore(), notifier, {"provision_node": provision}, FakeClock())
    offer = offer_for(b, job(60, cap=2.0))

    proposal = actions.propose("provision_node", {"offer": offer.model_dump()}, "no local GPU holds 60 GB", "job-1")
    actions.run_approved()
    assert nodes.list() == []  # nothing rented while it waits

    actions.approve(proposal.id)
    actions.run_approved()
    actions.run_approved()

    [node] = nodes.list()
    assert (node.kind, node.status, [g.model for g in node.gpus]) == ("cloud", "provisioning", ["a100-80gb"])
    assert [n.action_ids for n in notifier.sent] == [[proposal.id]]
