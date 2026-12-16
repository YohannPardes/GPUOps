"""The TelemetrySource contract, on every source. Replay, SSH (with canned command output) and NVML (over a fake
pynvml) run everywhere; NVML on the real driver joins under the `hardware` marker, since it needs a real GPU."""

import os
import stat
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gpuops.container import telemetry_source
from gpuops.domain.fleet import Gpu, NodeConfig, SshConfig
from gpuops.node_agent.sources.base import TelemetrySource, TelemetryUnavailable
from gpuops.node_agent.sources.nvml import NvmlSource
from gpuops.node_agent.sources.replay import ReplaySource
from gpuops.node_agent.sources.ssh import SshSource, ssh_runner
from tests.fakes import FakeClock, FakeNvml, FakeNvmlGpu, FakePsutil
from tests.modules.samples import batch

T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)

# What the node prints for SshSource's remote command: GPUs, their processes, then RAM (used,total MB) and the
# cpu line of /proc/stat (here 125 busy jiffies of 1000 since boot: 12.5 %).
# The second GPU is a data-center card: no fan, power not reported, and thermally throttled.
NVIDIA_SMI = """\
0, GPU-aaa, 87, 40, 24576, 32607, 59, 412.35, 2700, 14001, 45, 580.97, Not Active, Not Active, Not Active
1, GPU-bbb, 0, 0, 1, 81920, 91, [N/A], 1410, 1593, [N/A], 580.97, Not Active, Active, Not Active
---
4242, python, GPU-aaa, 24000
77, /usr/bin/Xorg, GPU-bbb, [N/A]
---
16000, 65536
cpu  100 0 25 875 0 0 0 0 0 0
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
    return ReplaySource(write_replay(tmp_path, node_id), node_id)


def _ssh(tmp_path: Path, node_id: str) -> TelemetrySource:
    return SshSource(node_id, FakeClock(T0), run_remote=lambda command: NVIDIA_SMI)


def _fake_nvml(tmp_path: Path, node_id: str) -> TelemetrySource:
    gpus = [FakeNvmlGpu(uuid="GPU-a", processes=[(4242, "python", None)]), FakeNvmlGpu(uuid="GPU-b", fan=None)]
    return NvmlSource(node_id, FakeClock(T0), nvml=FakeNvml(gpus), psutil=FakePsutil())


def _nvml(tmp_path: Path, node_id: str) -> TelemetrySource:
    return NvmlSource(node_id, FakeClock(T0))


@pytest.fixture(
    params=[_replay, _ssh, _fake_nvml, pytest.param(_nvml, marks=pytest.mark.hardware)],
    ids=["replay", "ssh", "fake-nvml", "nvml"],
)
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

    source = ReplaySource(path, "ws")
    replayed = [source.sample() for _ in range(3)]

    assert replayed == batches
    assert source.sample() is None
    assert source.sample() is None  # stays exhausted
    source.close()


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "ws.jsonl"
    path.write_text("\n" + batch("ws", T0).model_dump_json() + "\n\n")

    source = ReplaySource(path, "ws")
    assert source.sample() == batch("ws", T0)
    assert source.sample() is None
    source.close()


def test_a_replay_reports_as_its_own_node_whatever_node_it_was_recorded_on(tmp_path: Path) -> None:
    path = write_replay(tmp_path, "recorded-elsewhere", ticks=1)

    tick = ReplaySource(path, "ws").sample()

    assert tick is not None
    assert tick.node_id == "ws"
    assert tick.gpus == batch("recorded-elsewhere", T0).gpus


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


def test_ssh_measures_cpu_between_two_samples_without_waiting_on_the_node() -> None:
    later = NVIDIA_SMI.replace("cpu  100 0 25 875", "cpu  140 0 35 1025")  # 50 busy of 200 since the last poll
    outputs = iter([NVIDIA_SMI, later])
    source = SshSource("lab", FakeClock(T0), run_remote=lambda command: next(outputs))
    source.sample()

    tick = source.sample()

    assert tick is not None
    assert tick.system.cpu_pct == 25


def test_ssh_cpu_survives_a_reboot_of_the_node() -> None:
    rebooted = NVIDIA_SMI.replace("cpu  100 0 25 875", "cpu  10 0 0 30")  # counters restart near zero
    outputs = iter([NVIDIA_SMI, rebooted])
    source = SshSource("lab", FakeClock(T0), run_remote=lambda command: next(outputs))
    source.sample()

    tick = source.sample()

    assert tick is not None
    assert tick.system.cpu_pct == 25  # since the reboot


def test_ssh_raises_when_the_node_cannot_be_reached() -> None:
    def unreachable(command: str) -> str:
        raise ConnectionError("no route to host")

    with pytest.raises(ConnectionError):
        SshSource("lab", FakeClock(T0), run_remote=unreachable).sample()


def test_ssh_keeps_commas_in_process_names() -> None:
    output = NVIDIA_SMI.replace("4242, python,", "4242, python train.py --tags a,b,")

    tick = SshSource("lab", FakeClock(T0), run_remote=lambda command: output).sample()

    assert tick is not None
    assert tick.processes[0].name == "python train.py --tags a,b"
    assert tick.processes[0].used_memory_mb == 24000


def test_ssh_skips_processes_on_a_gpu_it_did_not_list() -> None:
    output = NVIDIA_SMI.replace("77, /usr/bin/Xorg, GPU-bbb", "77, /usr/bin/Xorg, GPU-zzz")

    tick = SshSource("lab", FakeClock(T0), run_remote=lambda command: output).sample()

    assert tick is not None
    assert [p.pid for p in tick.processes] == [4242]


def test_ssh_says_what_the_node_printed_when_nvidia_smi_fails() -> None:
    failed = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n---\n---\n1, 2\n3\n"

    with pytest.raises(TelemetryUnavailable, match="couldn't communicate with the NVIDIA driver"):
        SshSource("lab", FakeClock(T0), run_remote=lambda command: failed).sample()


# --- the ssh runner, against a stand-in `ssh` program on PATH ---

needs_posix = pytest.mark.skipif(os.name == "nt", reason="the stand-in ssh is a shell script")


def fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, script: str) -> Path:
    """Puts an `ssh` on PATH that records its arguments in args.txt, then runs `script`."""
    program = tmp_path / "bin" / "ssh"
    program.parent.mkdir()
    program.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {tmp_path}/args.txt\n{script}\n')
    program.chmod(program.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{program.parent}{os.pathsep}{os.environ['PATH']}")
    return tmp_path / "args.txt"


@needs_posix
def test_the_ssh_runner_returns_what_the_node_printed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = fake_ssh(tmp_path, monkeypatch, "echo hello")
    ssh = SshConfig(host="10.0.0.12", user="gpuops", key_file="/keys/gpuops", port=2222)

    assert ssh_runner(ssh)("nvidia-smi") == "hello\n"
    sent = args.read_text().splitlines()
    assert sent[-2:] == ["gpuops@10.0.0.12", "nvidia-smi"]
    assert {"/keys/gpuops", "2222", "BatchMode=yes"} <= set(sent)


@needs_posix
def test_the_ssh_runner_reuses_one_connection_across_ticks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = fake_ssh(tmp_path, monkeypatch, "true")
    ssh_runner(SshConfig(host="h", user="u", key_file="k"))("true")

    assert "ControlMaster=auto" in args.read_text().splitlines()


@needs_posix
def test_the_ssh_runner_raises_with_ssh_s_reason(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ssh(tmp_path, monkeypatch, "echo 'connect to host h port 22: Connection refused' >&2; exit 255")

    with pytest.raises(TelemetryUnavailable, match="Connection refused"):
        ssh_runner(SshConfig(host="h", user="u", key_file="k"))("true")


# --- nvml, over a fake pynvml ---


def test_nvml_converts_nvml_units_and_codes() -> None:
    hot = FakeNvmlGpu(
        uuid="GPU-b",
        used_bytes=24 * 1024**3,
        power_mw=412_350,
        fan=None,
        throttle=FakeNvml.nvmlClocksEventReasonSwThermalSlowdown,
        processes=[(4242, "python", None), (77, "Xorg", 512 * 1024**2)],
    )
    nvml = FakeNvml([FakeNvmlGpu(uuid="GPU-a"), hot], cuda=12080)

    tick = NvmlSource("ws", FakeClock(T0), nvml=nvml, psutil=FakePsutil(cpu=12.5)).sample()

    assert tick is not None
    gpu = tick.gpus[1]
    assert (gpu.index, gpu.uuid, gpu.memory_used_mb, gpu.power_w) == (1, "GPU-b", 24 * 1024, 412.35)
    assert (gpu.fan_pct, gpu.throttle_reasons) == (None, ["sw_thermal_slowdown"])
    assert (gpu.driver_version, gpu.cuda_version) == ("580.97", "12.8")
    assert [(p.pid, p.name, p.gpu_index, p.used_memory_mb) for p in tick.processes] == [
        (4242, "python", 1, None),
        (77, "Xorg", 1, 512),
    ]
    assert (tick.system.cpu_pct, tick.system.ram_used_mb, tick.system.ram_total_mb) == (12.5, 16 * 1024, 64 * 1024)


def test_nvml_shuts_down_when_it_cannot_open_the_gpus() -> None:
    nvml = FakeNvml([FakeNvmlGpu(uuid="GPU-a")], fail_on_handles=True)

    with pytest.raises(FakeNvml.NVMLError):
        NvmlSource("ws", FakeClock(T0), nvml=nvml, psutil=FakePsutil())
    assert not nvml.initialised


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
