"""The FleetState contract: telemetry is checked against the fleet, and node status follows when the control plane
last heard from each node."""

from datetime import timedelta

import pytest

from gpuops.domain.fleet import CloudConfig, FleetConfig, FleetDefaults, Gpu, GpuModel, Node, NodeConfig
from gpuops.fleet.state import FleetState, UnknownNode
from tests.fakes import FakeClock, InMemoryMetricsStore, InMemoryNodeStore
from tests.modules.samples import batch

TIMEOUT_S = 15
FLEET = FleetConfig(
    gpu_models={
        "big": GpuModel(name="Big GPU", vram_gb=32, power_limit_w=500),
        "huge": GpuModel(name="Huge GPU", vram_gb=80, power_limit_w=400),
    },
    defaults=FleetDefaults(vram_reserve_gb=2, heartbeat_timeout_s=TIMEOUT_S),
    nodes=[
        NodeConfig(id="ws", kind="local", source="nvml", gpus=[Gpu(index=0, model="big")]),
        NodeConfig(id="old", kind="local", source="nvml", enabled=False, gpus=[Gpu(index=0, model="big")]),
    ],
    cloud=CloudConfig(max_nodes=1, max_cost_per_hour=3, idle_stop_minutes=15),
)
RENTED = Node(
    id="cloud-1",
    kind="cloud",
    provider="sim",
    cost_per_hour=1.6,
    status="provisioning",
    gpus=[Gpu(index=0, model="huge")],
)


class Rig:
    def __init__(self) -> None:
        self.clock = FakeClock()
        self.nodes = InMemoryNodeStore()
        self.metrics = InMemoryMetricsStore()
        self.state = self.restart()

    def restart(self) -> FleetState:
        return FleetState(FLEET, self.nodes, self.metrics, self.clock)

    def status(self, node_id: str) -> str:
        return next(v.status for v in self.state.views() if v.id == node_id)


@pytest.fixture
def rig() -> Rig:
    return Rig()


def test_enabled_declared_nodes_are_known_and_offline_until_they_report(rig: Rig) -> None:
    assert [v.id for v in rig.state.views()] == ["ws"]
    assert rig.status("ws") == "offline"
    assert [n.id for n in rig.nodes.list()] == ["ws"]


def test_a_reporting_node_is_online_with_its_latest_measurements(rig: Rig) -> None:
    rig.state.accept(batch("ws", rig.clock(), util=77.0, mem_mb=4096.0, temp=65.0))

    [view] = rig.state.views()
    assert (view.status, view.last_seen) == ("online", rig.clock())
    [gpu] = view.gpus
    assert (gpu.vram_total_gb, gpu.utilization_pct, gpu.memory_used_mb, gpu.temperature_c) == (32, 77, 4096, 65)


def test_status_follows_the_control_planes_clock_not_the_nodes(rig: Rig) -> None:
    skewed = rig.clock() - timedelta(minutes=5)  # the node's clock is 5 minutes behind
    rig.state.accept(batch("ws", skewed))

    assert rig.status("ws") == "online"
    assert rig.metrics.latest("ws").collected_at == rig.clock()  # type: ignore[union-attr]


def test_a_silent_node_goes_offline_after_the_heartbeat_timeout_and_the_store_follows(rig: Rig) -> None:
    rig.state.accept(batch("ws", rig.clock()))
    rig.state.refresh()
    assert rig.nodes.get("ws").status == "online"  # type: ignore[union-attr]

    rig.clock.advance(TIMEOUT_S + 1)
    rig.state.refresh()
    assert rig.status("ws") == "offline"
    assert rig.nodes.get("ws").status == "offline"  # type: ignore[union-attr]


def test_telemetry_from_anything_undeclared_is_refused_and_not_stored(rig: Rig) -> None:
    for bad in (batch("ghost", rig.clock()), batch("old", rig.clock()), batch("ws", rig.clock(), gpu_index=3)):
        with pytest.raises(UnknownNode):
            rig.state.accept(bad)
    assert rig.metrics.latest("ws") is None
    assert rig.metrics.latest("ghost") is None


def test_a_rented_node_is_provisioning_until_it_reports_then_online(rig: Rig) -> None:
    rig.nodes.upsert(RENTED)
    assert rig.status("cloud-1") == "provisioning"

    rig.state.accept(batch("cloud-1", rig.clock()))
    assert rig.status("cloud-1") == "online"
    assert [v.id for v in rig.state.views()] == ["ws", "cloud-1"]


def test_a_stopped_rented_node_stays_stopped(rig: Rig) -> None:
    rig.nodes.upsert(RENTED.model_copy(update={"status": "stopped"}))
    rig.state.refresh()
    assert rig.status("cloud-1") == "stopped"


def test_gpu_states_join_the_catalog_the_measurements_and_the_cost(rig: Rig) -> None:
    rig.nodes.upsert(RENTED)
    rig.state.accept(batch("ws", rig.clock(), mem_mb=8192.0))

    states = {s.node_id: s for s in rig.state.gpu_states()}
    ws, cloud = states["ws"], states["cloud-1"]
    assert (ws.vram_total_gb, ws.vram_used_gb, ws.online, ws.cost_per_hour, ws.node_kind) == (32, 8, True, 0, "local")
    assert (cloud.vram_total_gb, cloud.vram_used_gb, cloud.online, cloud.cost_per_hour) == (80, 0, False, 1.6)
    assert {s.vram_committed_gb for s in states.values()} == {0}


def test_a_released_node_measures_nothing_until_its_next_report(rig: Rig) -> None:
    rig.state.accept(batch("ws", rig.clock(), mem_mb=20480.0))

    rig.state.released("ws")  # the job that used those 20 GB just exited
    [gpu] = rig.state.gpu_states()
    assert (gpu.vram_used_gb, gpu.online) == (0, True)

    rig.clock.advance(2)
    rig.state.accept(batch("ws", rig.clock(), mem_mb=1024.0))
    [gpu] = rig.state.gpu_states()
    assert gpu.vram_used_gb == 1


def test_last_seen_and_status_survive_a_restart(rig: Rig) -> None:
    rig.state.accept(batch("ws", rig.clock()))
    rig.clock.advance(5)

    restarted = rig.restart()
    [view] = restarted.views()
    assert (view.status, view.last_seen) == ("online", rig.clock() - timedelta(seconds=5))
