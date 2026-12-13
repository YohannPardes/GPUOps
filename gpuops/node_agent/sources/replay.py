"""Replays recorded telemetry from a JSONL file, one TelemetryBatch per line. For demos and evaluation."""

from pathlib import Path

from gpuops.domain.telemetry import TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource


class ReplaySource(TelemetrySource):
    def __init__(self, path: Path) -> None:
        self._path = path

    def sample(self) -> TelemetryBatch | None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
