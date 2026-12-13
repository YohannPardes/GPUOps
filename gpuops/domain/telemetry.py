"""Telemetry sent by node agents every few seconds, and the history read back from it."""

from datetime import datetime

from pydantic import BaseModel, Field


class GpuSample(BaseModel):
    index: int = Field(ge=0)
    uuid: str
    utilization_pct: float = Field(ge=0, le=100)
    memory_util_pct: float = Field(ge=0, le=100)
    memory_used_mb: float = Field(ge=0)
    memory_total_mb: float = Field(gt=0)
    temperature_c: float
    power_w: float = Field(ge=0)
    sm_clock_mhz: float | None = None
    mem_clock_mhz: float | None = None
    fan_pct: float | None = None
    throttle_reasons: list[str] = []  # e.g. ["sw_thermal_slowdown"]
    driver_version: str | None = None
    cuda_version: str | None = None


class GpuProcess(BaseModel):
    pid: int
    name: str
    gpu_index: int
    used_memory_mb: float | None = None  # None under Windows WDDM


class SystemSample(BaseModel):
    cpu_pct: float = Field(ge=0, le=100)
    ram_used_mb: float = Field(ge=0)
    ram_total_mb: float = Field(gt=0)


class TelemetryBatch(BaseModel):
    """One sampling tick of one node."""

    node_id: str
    collected_at: datetime
    gpus: list[GpuSample]
    system: SystemSample
    processes: list[GpuProcess] = []


class GpuPoint(BaseModel):
    """One history bucket of one GPU: averages plus the peaks incidents care about."""

    ts: datetime
    utilization_pct: float
    memory_used_mb: float
    memory_used_max_mb: float
    temperature_c: float
    temperature_max_c: float
    power_w: float
    throttled: bool


class SystemPoint(BaseModel):
    ts: datetime
    cpu_pct: float
    cpu_max_pct: float
    ram_used_mb: float
