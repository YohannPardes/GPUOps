"""Telemetry of a Linux machine reached over SSH: nvidia-smi for the GPUs, free and /proc/stat for the host."""

import os
import subprocess
from collections.abc import Callable
from datetime import datetime

from gpuops.domain.fleet import SshConfig
from gpuops.domain.telemetry import GpuProcess, GpuSample, SystemSample, TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource, TelemetryUnavailable

RunRemote = Callable[[str], str]  # runs a shell command on the node and returns its stdout

THROTTLE_REASONS = ["hw_slowdown", "sw_thermal_slowdown", "sw_power_cap"]
GPU_FIELDS = [
    "index", "uuid", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "temperature.gpu",
    "power.draw", "clocks.sm", "clocks.mem", "fan.speed", "driver_version",
    *(f"clocks_event_reasons.{reason}" for reason in THROTTLE_REASONS),
]  # fmt: skip
CSV = "--format=csv,noheader,nounits"
# Three sections split by "---": one line per GPU, one per GPU process, then "ram_used,ram_total" (MB) and the
# cpu line of /proc/stat. CPU % comes from the difference between two polls, so nothing waits on the node.
COMMAND = " ; ".join(
    [
        f"nvidia-smi --query-gpu={','.join(GPU_FIELDS)} {CSV}",
        "echo ---",
        f"nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory {CSV}",
        "echo ---",
        "free -m | awk '/^Mem:/ {print $3\", \"$2}'",
        "head -1 /proc/stat",
    ]
)


TIMEOUT_S = 10  # a dead node must not hold the agent's loop for long
# One master connection per node, kept 60 s after the last tick, so each tick skips the SSH handshake.
REUSE = ["-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/gpuops-%C", "-o", "ControlPersist=60"]


def ssh_runner(ssh: SshConfig) -> RunRemote:
    """Runs commands through the system `ssh` client, with the node's key and no password prompt.
    Raises TelemetryUnavailable with ssh's own reason when the node can't be reached in time."""
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", *(REUSE if os.name != "nt" else [])]
    target = ["ssh", "-i", ssh.key_file, "-p", str(ssh.port), *options, f"{ssh.user}@{ssh.host}"]

    def run(command: str) -> str:
        try:
            done = subprocess.run([*target, command], capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            raise TelemetryUnavailable(f"{ssh.host}: no answer in {TIMEOUT_S} s") from e
        if done.returncode == 255:  # ssh's own failure, not the remote command's
            raise TelemetryUnavailable(f"{ssh.host}: {done.stderr.strip()}")
        return done.stdout

    return run


class SshSource(TelemetrySource):
    """Runs one command per sample on the node through `run_remote` (ssh_runner in production, canned output in
    tests) and parses its three sections."""

    def __init__(self, node_id: str, clock: Callable[[], datetime], run_remote: RunRemote) -> None:
        self._node_id = node_id
        self._clock = clock
        self._run_remote = run_remote
        self._last_cpu: tuple[int, int] | None = None  # (busy, total) jiffies at the previous poll

    def sample(self) -> TelemetryBatch | None:
        """Never None: a live machine has no end. Raises TelemetryUnavailable when the node can't be reached or
        its tools fail."""
        output = self._run_remote(COMMAND)
        try:
            gpu_section, process_section, host_section = output.split("---")
            gpus = [_gpu(row) for row in _rows(gpu_section)]
            [ram_used, ram_total], [cpu_line] = _rows(host_section)
            cpu = self._cpu_pct(cpu_line)
        except ValueError as e:  # nvidia-smi printed an error instead of its CSV
            raise TelemetryUnavailable(f"{self._node_id}: unexpected output: {output.strip()[:300]}") from e
        index_of = {gpu.uuid: gpu.index for gpu in gpus}
        processes = [
            GpuProcess(pid=int(pid), name=name, gpu_index=index_of[uuid], used_memory_mb=_number(mem))
            for pid, name, uuid, mem in map(_process_row, process_section.strip().splitlines())
            if uuid in index_of  # a GPU missing from the first query (e.g. lost mid-tick)
        ]
        system = SystemSample(cpu_pct=cpu, ram_used_mb=float(ram_used), ram_total_mb=float(ram_total))
        return TelemetryBatch(
            node_id=self._node_id, collected_at=self._clock(), gpus=gpus, system=system, processes=processes
        )

    def _cpu_pct(self, line: str) -> float:
        """Busy share of the jiffies since the previous poll (since boot on the first one, or after a reboot)."""
        jiffies = [int(n) for n in line.split()[1:9]]  # user nice system idle iowait irq softirq steal
        total, idle = sum(jiffies), jiffies[3] + jiffies[4]
        last_busy, last_total = self._last_cpu if self._last_cpu and self._last_cpu[1] <= total else (0, 0)
        self._last_cpu = (total - idle, total)
        return 100 * (total - idle - last_busy) / max(total - last_total, 1)

    def close(self) -> None:
        pass  # the shared SSH connection closes itself 60 s after the last sample (ControlPersist)


def _rows(section: str) -> list[list[str]]:
    """The CSV lines of a section, split into trimmed cells."""
    return [[cell.strip() for cell in line.split(",")] for line in section.strip().splitlines()]


def _process_row(line: str) -> list[str]:
    """pid, name, gpu_uuid, used_memory. The name may hold commas, so split the other fields off its ends."""
    pid, rest = line.split(",", 1)
    return [cell.strip() for cell in [pid, *rest.rsplit(",", 2)]]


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
