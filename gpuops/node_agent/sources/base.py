"""Where a node's telemetry comes from: NVML on the machine, nvidia-smi over SSH, or a replay file."""

from abc import ABC, abstractmethod

from gpuops.domain.telemetry import TelemetryBatch


class TelemetrySource(ABC):
    @abstractmethod
    def sample(self) -> TelemetryBatch | None:
        """The current tick, or None when the source is exhausted (end of a replay)."""

    @abstractmethod
    def close(self) -> None:
        """Release handles (NVML, SSH connection)."""


class TelemetryUnavailable(Exception):
    """The node couldn't be read this tick (unreachable, or its tools failed). The message says why."""
