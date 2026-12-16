"""Valid domain records for module tests."""

from datetime import datetime
from typing import Any

from gpuops.domain.fleet import Gpu, Node, NodeStatus
from gpuops.domain.telemetry import GpuSample, SystemSample, TelemetryBatch


def batch(
    node_id: str, at: datetime, gpu_index: int = 0, gpus: dict[int, dict[str, Any]] | None = None, **o: Any
) -> TelemetryBatch:
    """One sample of a node. `gpus` gives several GPUs, each with its own values on top of `o`."""
    return TelemetryBatch(
        node_id=node_id,
        collected_at=at,
        gpus=[_gpu(node_id, i, o | values) for i, values in (gpus or {gpu_index: {}}).items()],
        system=SystemSample(cpu_pct=o.get("cpu", 20.0), ram_used_mb=o.get("ram_mb", 16000.0), ram_total_mb=65536.0),
    )


def _gpu(node_id: str, index: int, o: dict[str, Any]) -> GpuSample:
    return GpuSample(
        index=index,
        uuid=f"GPU-{node_id}-{index}",
        utilization_pct=o.get("util", 50.0),
        memory_util_pct=40.0,
        memory_used_mb=o.get("mem_mb", 8192.0),
        memory_total_mb=o.get("mem_total_mb", 32768.0),
        temperature_c=o.get("temp", 60.0),
        power_w=300.0,
        throttle_reasons=o.get("throttle", []),
    )


def node(node_id: str, gpus: int = 1, status: NodeStatus = "online") -> Node:
    return Node(id=node_id, kind="local", status=status, gpus=[Gpu(index=i, model="test-gpu") for i in range(gpus)])
