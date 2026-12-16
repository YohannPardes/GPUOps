"""The TelemetrySource contract, on every source. Replay and SSH (with canned command output) run everywhere;
NVML joins under the `hardware` marker, since it needs a real GPU."""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gpuops.container import telemetry_source
from gpuops.domain.fleet import Gpu, NodeConfig, SshConfig
from gpuops.node_agent.sources.base import TelemetrySource
from gpuops.node_agent.sources.nvml import NvmlSource
from gpuops.node_agent.sources.replay import ReplaySource
from gpuops.node_agent.sources.ssh import SshSource
from tests.fakes import FakeClock
from tests.modules.samples import batch

T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)

# What the node prints for SshSource's remote command: GPUs, their processes, then RAM (used,total MB) and CPU %.
# The second GPU is a data-center card: no fan, power not reported, and thermally throttled.
NVIDIA_SMI = """\
0, GPU-aaa, 87, 40, 24576, 32607, 59, 412.35, 2700, 14001, 45, 580.97, Not Active, Not Active, Not Active
1, GPU-bbb, 0, 0, 1, 81920, 91, [N/A], 1410, 1593, [N/A], 580.97, Not Active, Active, Not Active
---
4242, python, GPU-aaa, 24000
77, /usr/bin/Xorg, GPU-bbb, [N/A]
---
16000, 65536
12.5
"""


def write_replay(tmp_path: Path, node_id: str, ticks: int = 3) -> Path:
    path = tmp_path / f"{node_id}.jsonl"
    path.write_text(
        "".join(batch(node_id, T0 + timedelta(seconds=2 * i)).model_dump_json() + "\n" for i in range(ticks))
    )
    return path


# --- the contract every source keeps ---

MakeSource = Callable[[Path, str], TelemetrySource]


def _replay(tmp_path: Path, node_id: str) -> TelemetrySource:
    return ReplaySource(write_replay(tmp_path, node_id))


def _ssh(tmp_path: Path, node_id: str) -> TelemetrySource:
    return SshSource(node_id, FakeClock(T0), run_remote=lambda command: NVIDIA_SMI)


def _nvml(tmp_path: Path, node_id: str) -> TelemetrySource:
    return NvmlSource(node_id, FakeClock(T0))


@pytest.fixture(params=[_replay, _ssh, pytest.param(_nvml, marks=pytest.mark.hardware)], ids=["replay", "ssh", "nvml"])
def source(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[TelemetrySource]:
    make: MakeSource = request.param
    made = make(tmp_path, "node-1")
    yield made
    made.close()


def test_a_sample_is_one_tick_of_its_node(source: TelemetrySource) -> None:
    tick = source.sample()

    assert tick is not None
    assert tick.node_id == "node-1"
    assert tick.gpus
    assert len({gpu.index for gpu in tick.gpus}) == len(tick.gpus)
    assert all(gpu.memory_used_mb <= gpu.memory_total_mb for gpu in tick.gpus)
    gpu_indices = {gpu.index for gpu in tick.gpus}
    assert all(p.gpu_index in gpu_indices for p in tick.processes)


def test_sampling_again_gives_another_tick(source: TelemetrySource) -> None:
    assert source.sample() is not None
    assert source.sample() is not None


def test_closing_twice_is_harmless(source: TelemetrySource) -> None:
    source.close()
    source.close()


# --- replay ---


def test_a_replay_yields_its_batches_in_order_then_none(tmp_path: Path) -> None:
    batches = [batch("ws", T0 + timedelta(seconds=2 * i), util=float(i)) for i in range(3)]
    path = tmp_path / "ws.jsonl"
    path.write_text("".join(b.model_dump_json() + "\n" for b in batches))

    source = ReplaySource(path)
    replayed = [source.sample() for _ in range(3)]

    assert replayed == batches
    assert source.sample() is None
    assert source.sample() is None  # stays exhausted
    source.close()


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "ws.jsonl"
    path.write_text("\n" + batch("ws", T0).model_dump_json() + "\n\n")

    source = ReplaySource(path)
    assert source.sample() == batch("ws", T0)
    assert source.sample() is None


# --- ssh ---


def test_ssh_reads_every_gpu_and_the_host() -> None:
    clock = FakeClock(T0)
    tick = SshSource("lab", clock, run_remote=lambda command: NVIDIA_SMI).sample()

    assert tick is not None
    assert tick.collected_at == T0
    first, second = tick.gpus
    assert (first.index, first.uuid, first.utilization_pct, first.memory_util_pct) == (0, "GPU-aaa", 87, 40)
    assert (first.memory_used_mb, first.memory_total_mb, first.temperature_c, first.power_w) == (
        24576,
        32607,
        59,
        412.35,
    )
    assert (first.sm_clock_mhz, first.mem_clock_mhz, first.fan_pct, first.driver_version) == (2700, 14001, 45, "580.97")
    assert first.throttle_reasons == []
    assert second.fan_pct is None  # "[N/A]" is unknown, not zero
    assert second.power_w == 0
    assert second.throttle_reasons == ["sw_thermal_slowdown"]
    assert (tick.system.ram_used_mb, tick.system.ram_total_mb, tick.system.cpu_pct) == (16000, 65536, 12.5)


def test_ssh_maps_processes_to_their_gpu_index() -> None:
    tick = SshSource("lab", FakeClock(T0), run_remote=lambda command: NVIDIA_SMI).sample()

    assert tick is not None
    assert [(p.pid, p.name, p.gpu_index, p.used_memory_mb) for p in tick.processes] == [
        (4242, "python", 0, 24000),
        (77, "/usr/bin/Xorg", 1, None),
    ]


def test_ssh_stamps_each_tick_with_the_clock() -> None:
    clock = FakeClock(T0)
    source = SshSource("lab", clock, run_remote=lambda command: NVIDIA_SMI)
    source.sample()
    clock.advance(2)

    tick = source.sample()
    assert tick is not None
    assert tick.collected_at == T0 + timedelta(seconds=2)


def test_ssh_raises_when_the_node_cannot_be_reached() -> None:
    def unreachable(command: str) -> str:
        raise ConnectionError("no route to host")

    with pytest.raises(ConnectionError):
        SshSource("lab", FakeClock(T0), run_remote=unreachable).sample()


# --- which source a node gets ---


def node(source: str, **extra: object) -> NodeConfig:
    return NodeConfig.model_validate(
        {"id": "n1", "kind": "local", "source": source, "gpus": [Gpu(index=0, model="m")], **extra}
    )


def test_a_replay_node_replays_its_file(tmp_path: Path) -> None:
    path = write_replay(tmp_path, "n1", ticks=1)

    source = telemetry_source(node("replay", replay_file=str(path)), FakeClock(T0))

    assert source.sample() == batch("n1", T0)
    assert source.sample() is None


def test_an_ssh_node_gets_a_source_without_connecting_yet() -> None:
    ssh = SshConfig(host="10.255.255.1", user="gpuops", key_file="/nonexistent")
    assert isinstance(telemetry_source(node("ssh", ssh=ssh), FakeClock(T0)), TelemetrySource)


@pytest.mark.hardware
def test_an_nvml_node_reads_this_machine() -> None:
    source = telemetry_source(node("nvml"), FakeClock(T0))
    assert source.sample() is not None
    source.close()
