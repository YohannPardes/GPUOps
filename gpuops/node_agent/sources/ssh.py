"""Telemetry of a Linux machine reached over SSH: nvidia-smi for the GPUs, free and vmstat for the host."""

import subprocess
from collections.abc import Callable
from datetime import datetime

from gpuops.domain.fleet import SshConfig
from gpuops.domain.telemetry import GpuProcess, GpuSample, SystemSample, TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource

RunRemote = Callable[[str], str]  # runs a shell command on the node and returns its stdout

THROTTLE_REASONS = ["hw_slowdown", "sw_thermal_slowdown", "sw_power_cap"]
GPU_FIELDS = [
    "index", "uuid", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "temperature.gpu",
    "power.draw", "clocks.sm", "clocks.mem", "fan.speed", "driver_version",
    *(f"clocks_event_reasons.{reason}" for reason in THROTTLE_REASONS),
]  # fmt: skip
CSV = "--format=csv,noheader,nounits"
# Three sections split by "---": one line per GPU, one per GPU process, then "ram_used,ram_total" (MB) and cpu %.
COMMAND = " ; ".join(
    [
        f"nvidia-smi --query-gpu={','.join(GPU_FIELDS)} {CSV}",
        "echo ---",
        f"nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory {CSV}",
        "echo ---",
        "free -m | awk '/^Mem:/ {print $3\", \"$2}'",
        "vmstat 1 2 | tail -1 | awk '{print 100 - $15}'",  # second line: CPU busy over the last second
    ]
)


def ssh_runner(ssh: SshConfig) -> RunRemote:
    """Runs commands through the system `ssh` client, with the node's key and no password prompt."""
    target = ["ssh", "-i", ssh.key_file, "-p", str(ssh.port), "-o", "BatchMode=yes", f"{ssh.user}@{ssh.host}"]

    def run(command: str) -> str:
        return subprocess.run([*target, command], capture_output=True, text=True, check=True, timeout=30).stdout

    return run


class SshSource(TelemetrySource):
    def __init__(self, node_id: str, clock: Callable[[], datetime], run_remote: RunRemote) -> None:
        self._node_id = node_id
        self._clock = clock
        self._run_remote = run_remote

    def sample(self) -> TelemetryBatch | None:
        """Never None: a live machine has no end. Raises when the node can't be reached."""
        gpu_lines, process_lines, host_lines = (_rows(s) for s in self._run_remote(COMMAND).split("---"))
        gpus = [_gpu(row) for row in gpu_lines]
        index_of = {gpu.uuid: gpu.index for gpu in gpus}
        processes = [
            GpuProcess(pid=int(pid), name=name, gpu_index=index_of[uuid], used_memory_mb=_number(mem))
            for pid, name, uuid, mem in process_lines
        ]
        [ram_used, ram_total], [cpu] = host_lines
        system = SystemSample(cpu_pct=float(cpu), ram_used_mb=float(ram_used), ram_total_mb=float(ram_total))
        return TelemetryBatch(
            node_id=self._node_id, collected_at=self._clock(), gpus=gpus, system=system, processes=processes
        )

    def close(self) -> None:
        pass  # each sample opens and closes its own connection


def _rows(section: str) -> list[list[str]]:
    return [[cell.strip() for cell in line.split(",")] for line in section.strip().splitlines()]


def _number(cell: str) -> float | None:
    """nvidia-smi prints "[N/A]" (or "N/A") for what a GPU doesn't report."""
    return None if "N/A" in cell else float(cell)


def _gpu(row: list[str]) -> GpuSample:
    index, uuid, util, mem_util, mem_used, mem_total, temp, power, sm, mem_clock, fan, driver, *throttle = row
    return GpuSample(
        index=int(index),
        uuid=uuid,
        utilization_pct=float(util),
        memory_util_pct=float(mem_util),
        memory_used_mb=float(mem_used),
        memory_total_mb=float(mem_total),
        temperature_c=float(temp),
        power_w=_number(power) or 0.0,
        sm_clock_mhz=_number(sm),
        mem_clock_mhz=_number(mem_clock),
        fan_pct=_number(fan),
        throttle_reasons=[
            reason for reason, state in zip(THROTTLE_REASONS, throttle, strict=True) if state == "Active"
        ],
        driver_version=driver,
    )
