"""Valid domain records for module tests."""

from datetime import datetime
from typing import Any

from gpuops.domain.telemetry import GpuSample, SystemSample, TelemetryBatch


def batch(node_id: str, at: datetime, gpu_index: int = 0, **o: Any) -> TelemetryBatch:
    return TelemetryBatch(
        node_id=node_id,
        collected_at=at,
        gpus=[
            GpuSample(
                index=gpu_index,
                uuid=f"GPU-{node_id}-{gpu_index}",
                utilization_pct=o.get("util", 50.0),
                memory_util_pct=40.0,
                memory_used_mb=o.get("mem_mb", 8192.0),
                memory_total_mb=o.get("mem_total_mb", 32768.0),
                temperature_c=o.get("temp", 60.0),
                power_w=300.0,
                throttle_reasons=o.get("throttle", []),
            )
        ],
        system=SystemSample(cpu_pct=o.get("cpu", 20.0), ram_used_mb=o.get("ram_mb", 16000.0), ram_total_mb=65536.0),
    )
