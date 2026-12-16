"""Replays recorded telemetry from a JSONL file, one TelemetryBatch per line. For demos and evaluation."""

from pathlib import Path

from gpuops.domain.telemetry import TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource


class ReplaySource(TelemetrySource):
    def __init__(self, path: Path) -> None:
        self._lines = iter(path.read_text().splitlines())

    def sample(self) -> TelemetryBatch | None:
        for line in self._lines:
            if line.strip():
                return TelemetryBatch.model_validate_json(line)
        return None

    def close(self) -> None:
        pass  # the file was read whole: nothing to release
