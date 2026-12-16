"""The cloud-burst flow across modules: a job no local GPU holds waits, a rental is proposed for it once, and it is
rented only after a person approves; a rejected rental cancels the job."""

from itertools import count
from typing import Any

from gpuops.actions.service import ActionService
from gpuops.domain.actions import ActionProposal, ProvisionNode
from gpuops.domain.fleet import CloudConfig, GpuModel, GpuOffer, GpuState
from gpuops.domain.jobs import JobSpec, SchedulingConfig
from gpuops.fleet.cloud.burst import CloudBurst
from gpuops.fleet.cloud.planner import BurstPlanner
from gpuops.fleet.cloud.simulated import SimulatedProvider
from gpuops.scheduler.placement import BestFitPlacement
from gpuops.scheduler.scheduler import Scheduler
from tests.fakes import FakeClock, InMemoryActionStore, InMemoryJobStore, InMemoryNodeStore, RecordingNotifier

CATALOG = {"a100-80gb": GpuModel(name="NVIDIA A100 80GB", vram_gb=80, power_limit_w=400)}
LOCAL = GpuState(
    node_id="ws", gpu_index=0, node_kind="local", vram_total_gb=32, vram_used_gb=0, vram_committed_gb=0, online=True
)


class Rig:
    def __init__(self) -> None:
        clock, ids = FakeClock(), count(1)
        self.nodes = InMemoryNodeStore()
        config = CloudConfig(max_nodes=1, max_cost_per_hour=3.0, idle_stop_minutes=15)
        provider = SimulatedProvider([GpuOffer(model="a100-80gb", gpus=1, cost_per_hour=1.6)], CATALOG)
        self.burst = CloudBurst({provider.name: provider}, config, self.nodes)
        self.scheduler = Scheduler(
            InMemoryJobStore(),
            BestFitPlacement(SchedulingConfig()),
            clock,
            lambda: f"job-{next(ids)}",
            could_rent=self.burst.could_hold,
        )

        def rent(proposal: ActionProposal) -> None:
            action = proposal.action
            assert isinstance(action, ProvisionNode)
            self.burst.provision(action.provider, action.offer_id)

        self.notifier = RecordingNotifier()
        self.proposals = InMemoryActionStore()
        self.actions = ActionService(self.proposals, self.notifier, {"provision_node": rent}, clock)
        self.planner = BurstPlanner(self.scheduler, self.burst, self.actions)

    def submit(self, vram: float, **spec: Any) -> str:
        return self.scheduler.submit(
            JobSpec(name="finetune", command=["python", "t.py"], estimated_vram_gb=vram, **spec)
        ).id

    def status(self, job_id: str) -> str:
        job = self.scheduler.get(job_id)
        assert job is not None
        return job.status

    def tick(self) -> None:
        self.scheduler.cycle([LOCAL], 2)
        self.planner.plan()
        self.actions.run_approved()


def test_a_job_too_big_for_local_gpus_gets_one_rental_proposal_for_itself() -> None:
    rig = Rig()
    job_id = rig.submit(60, allow_cloud=True, max_cost_per_hour=2.0)
    for _ in range(3):
        rig.tick()

    [proposal] = rig.proposals.list()
    assert isinstance(proposal.action, ProvisionNode) and proposal.action.job_id == job_id
    assert proposal.status == "pending"
    assert rig.nodes.list() == []
    assert rig.status(job_id) == "queued"


def test_the_node_is_rented_once_a_person_approves() -> None:
    rig = Rig()
    rig.submit(60, allow_cloud=True)
    rig.tick()
    [pending] = [n.action_ids for n in rig.notifier.sent]

    rig.actions.approve(pending[0])
    rig.tick()
    rig.tick()

    [node] = rig.nodes.list()
    assert (node.kind, node.status) == ("cloud", "provisioning")


def test_a_rejected_rental_cancels_the_job_and_rents_nothing() -> None:
    rig = Rig()
    job_id = rig.submit(60, allow_cloud=True)
    rig.tick()
    [pending] = [n.action_ids for n in rig.notifier.sent]

    rig.actions.reject(pending[0])
    rig.tick()

    assert rig.status(job_id) == "cancelled"
    assert rig.nodes.list() == []


def test_a_job_over_its_own_cost_cap_is_rejected_without_asking() -> None:
    rig = Rig()
    job_id = rig.submit(60, allow_cloud=True, max_cost_per_hour=1.0)
    rig.tick()

    assert rig.status(job_id) == "rejected"
    assert rig.notifier.sent == []
