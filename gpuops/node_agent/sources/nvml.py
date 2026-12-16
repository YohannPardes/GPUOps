"""Telemetry of the machine the node agent runs on, read through NVML (nvidia-ml-py) and psutil.
Both come with the optional `node` dependency group."""

from collections.abc import Callable
from datetime import datetime

from gpuops.domain.telemetry import TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource


class NvmlSource(TelemetrySource):
    def __init__(self, node_id: str, clock: Callable[[], datetime]) -> None:
        """Initialises NVML. Raises when no NVIDIA driver is present."""
        raise NotImplementedError

    def sample(self) -> TelemetryBatch | None:
        """Never None: a live machine has no end."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
