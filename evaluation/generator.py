"""Synthetic telemetry for a scenario: what each node's agent would have recorded, written as replay JSONL."""

from datetime import datetime
from pathlib import Path

from evaluation.scenario import NodeLoad
from gpuops.domain.fleet import GpuModel, NodeConfig
from gpuops.domain.telemetry import TelemetryBatch


def generate(
    load: NodeLoad,
    node: NodeConfig,
    catalog: dict[str, GpuModel],
    end: datetime,
    duration_s: int,
    every_s: int,
    seed: int = 0,
) -> list[TelemetryBatch]:
    """A batch every `every_s` seconds over the `duration_s` before `end`, oldest first, for every GPU of `node`.
    Values follow `load` (GPUs it doesn't list idle) with a little deterministic noise from `seed`; a leak grows
    memory from the first sample. Nothing after `silent_after_s`. Readings stay within each model's VRAM."""
    raise NotImplementedError


def write_jsonl(batches: list[TelemetryBatch], path: Path) -> None:
    """One batch per line, the format ReplaySource reads."""
    raise NotImplementedError
