"""Where a node's telemetry comes from: NVML on the machine, nvidia-smi over SSH, or a replay file."""

from abc import ABC, abstractmethod

from gpuops.domain.telemetry import TelemetryBatch


class TelemetrySource(ABC):
    """Gives one TelemetryBatch of one node per call. The node agent calls it on its timer; container.py picks the
    implementation from the node's `source` in fleet.yaml."""

    @abstractmethod
    def sample(self) -> TelemetryBatch | None:
        """The current tick, or None when the source is exhausted (end of a replay). Live sources raise
        TelemetryUnavailable when the node can't be read this tick."""

    @abstractmethod
    def close(self) -> None:
        """Release what the source holds (NVML, the replay file). Calling it twice is harmless."""


class TelemetryUnavailable(Exception):
    """The node couldn't be read this tick (unreachable, or its tools failed). The message says why."""
