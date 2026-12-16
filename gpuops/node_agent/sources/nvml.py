"""Telemetry of the machine the node agent runs on, read through NVML (nvidia-ml-py) and psutil.
Both come with the optional `node` dependency group."""

from collections.abc import Callable
from datetime import datetime
from importlib import import_module
from typing import Any

from gpuops.domain.telemetry import GpuProcess, GpuSample, SystemSample, TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource

MB = 1024 * 1024


class NvmlSource(TelemetrySource):
    """Every GPU NVML sees on this machine, indexed in NVML order, plus host CPU and RAM from psutil."""

    def __init__(self, node_id: str, clock: Callable[[], datetime], nvml: Any = None, psutil: Any = None) -> None:
        """Initialises NVML. Raises when no NVIDIA driver is present. `nvml` and `psutil` default to the real
        pynvml and psutil modules; tests pass fakes with the same functions."""
        self._nvml: Any = nvml or import_module("pynvml")
        self._psutil: Any = psutil or import_module("psutil")
        self._node_id = node_id
        self._clock = clock
        nvml = self._nvml
        nvml.nvmlInit()
        self._open = True
        try:
            self._handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
            # fixed until the driver is updated, which needs a restart of the agent anyway
            self._driver = nvml.nvmlSystemGetDriverVersion()
            self._cuda = _cuda(nvml.nvmlSystemGetCudaDriverVersion())
        except Exception:
            self.close()
            raise
        self._psutil.cpu_percent()  # the first call only starts the measurement window

    def sample(self) -> TelemetryBatch | None:
        """Never None: a live machine has no end."""
        ram = self._psutil.virtual_memory()
        system = SystemSample(
            cpu_pct=self._psutil.cpu_percent(), ram_used_mb=ram.used / MB, ram_total_mb=ram.total / MB
        )
        return TelemetryBatch(
            node_id=self._node_id,
            collected_at=self._clock(),
            gpus=[self._gpu(i, h) for i, h in enumerate(self._handles)],
            system=system,
            processes=[p for i, h in enumerate(self._handles) for p in self._processes(i, h)],
        )

    def close(self) -> None:
        if self._open:
            self._nvml.nvmlShutdown()
            self._open = False

    def _gpu(self, index: int, handle: Any) -> GpuSample:
        nv = self._nvml
        rates = nv.nvmlDeviceGetUtilizationRates(handle)
        memory = nv.nvmlDeviceGetMemoryInfo(handle)
        throttle = nv.nvmlDeviceGetCurrentClocksEventReasons(handle)
        return GpuSample(
            index=index,
            uuid=nv.nvmlDeviceGetUUID(handle),
            utilization_pct=rates.gpu,
            memory_util_pct=rates.memory,
            memory_used_mb=memory.used / MB,
            memory_total_mb=memory.total / MB,
            temperature_c=nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU),
            power_w=nv.nvmlDeviceGetPowerUsage(handle) / 1000,  # NVML reports milliwatts
            sm_clock_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
            mem_clock_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_MEM),
            fan_pct=self._optional(nv.nvmlDeviceGetFanSpeed, handle),  # passively cooled cards have no fan
            throttle_reasons=[name for name, bit in self._throttle_bits().items() if throttle & bit],
            driver_version=self._driver,
            cuda_version=self._cuda,
        )

    def _processes(self, index: int, handle: Any) -> list[GpuProcess]:
        return [
            GpuProcess(
                pid=p.pid,
                name=self._optional(self._nvml.nvmlSystemGetProcessName, p.pid) or str(p.pid),
                gpu_index=index,
                used_memory_mb=p.usedGpuMemory / MB if p.usedGpuMemory else None,  # None under Windows WDDM
            )
            for p in self._nvml.nvmlDeviceGetComputeRunningProcesses(handle)
        ]

    def _throttle_bits(self) -> dict[str, int]:
        nv = self._nvml  # same names as the SSH source reports
        return {
            "hw_slowdown": nv.nvmlClocksEventReasonHwSlowdown,
            "sw_thermal_slowdown": nv.nvmlClocksEventReasonSwThermalSlowdown,
            "sw_power_cap": nv.nvmlClocksEventReasonSwPowerCap,
        }

    def _optional(self, read: Callable[[Any], Any], arg: Any) -> Any:
        try:
            return read(arg)
        except self._nvml.NVMLError:
            return None


def _cuda(version: int) -> str:
    """NVML encodes CUDA 12.8 as 12080."""
    return f"{version // 1000}.{version % 1000 // 10}"
