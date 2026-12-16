"""Replays recorded telemetry from a JSONL file, one TelemetryBatch per line. For demos and evaluation."""

from pathlib import Path

from gpuops.domain.telemetry import TelemetryBatch
from gpuops.node_agent.sources.base import TelemetrySource


class ReplaySource(TelemetrySource):
    """Gives the file's batches in order, one per call, then None for good."""

    def __init__(self, path: Path, node_id: str) -> None:
        """Every batch is reported as `node_id`, whatever node the file was recorded on."""
        self._file = path.open()  # read line by line: a day of 2 s ticks is tens of MB
        self._node_id = node_id

    def sample(self) -> TelemetryBatch | None:
        """The next non-blank line, or None at the end of the file."""
        for line in self._file:
            if line.strip():
                return TelemetryBatch.model_validate_json(line).model_copy(update={"node_id": self._node_id})
        return None

    def close(self) -> None:
        self._file.close()
