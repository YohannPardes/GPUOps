"""Synthetic telemetry for a scenario: what each node's agent would have recorded, written as replay JSONL."""

import random
from datetime import datetime, timedelta
from pathlib import Path

from evaluation.scenario import GpuLoad, NodeLoad
from gpuops.domain.fleet import GpuModel, NodeConfig
from gpuops.domain.telemetry import GpuSample, SystemSample, TelemetryBatch

MB_PER_GB = 1024
RAM_TOTAL_MB, RAM_USED_MB = 65536.0, 16384.0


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
    rng = random.Random(seed)
    loads = {g.index: g for g in load.gpus}
    start = end - timedelta(seconds=duration_s)
    batches = []
    for step in range(duration_s // every_s):
        elapsed = (step + 1) * every_s  # the last sample is taken at `end`
        if load.silent_after_s is not None and elapsed > load.silent_after_s:
            break
        gpus = [
            _gpu(node.id, g.index, loads.get(g.index, GpuLoad(index=g.index)), catalog[g.model], elapsed, rng)
            for g in node.gpus
        ]
        system = SystemSample(
            cpu_pct=_jitter(load.cpu_pct, 1.5, rng), ram_used_mb=RAM_USED_MB, ram_total_mb=RAM_TOTAL_MB
        )
        batches.append(
            TelemetryBatch(node_id=node.id, collected_at=start + timedelta(seconds=elapsed), gpus=gpus, system=system)
        )
    return batches


def write_jsonl(batches: list[TelemetryBatch], path: Path) -> None:
    """One batch per line, the format ReplaySource reads."""
    path.write_text("".join(b.model_dump_json() + "\n" for b in batches), encoding="utf-8")


def _gpu(node_id: str, index: int, load: GpuLoad, model: GpuModel, elapsed: float, rng: random.Random) -> GpuSample:
    total_mb = model.vram_gb * MB_PER_GB
    used_mb = (load.memory_used_gb + load.memory_growth_gb_per_min * elapsed / 60) * MB_PER_GB
    return GpuSample(
        index=index,
        uuid=f"GPU-{node_id}-{index}",
        utilization_pct=_jitter(load.utilization_pct, 1.5, rng),
        memory_util_pct=_jitter(load.utilization_pct * 0.6, 1.5, rng),
        memory_used_mb=min(total_mb, used_mb),
        memory_total_mb=total_mb,
        temperature_c=_jitter(load.temperature_c, 0.8, rng, high=120),
        power_w=model.power_limit_w * _jitter(load.power_pct, 1.0, rng) / 100,
        throttle_reasons=load.throttle_reasons,
    )


def _jitter(value: float, spread: float, rng: random.Random, high: float = 100) -> float:
    """`value` plus uniform noise, kept within 0 and `high`."""
    return min(high, max(0.0, value + rng.uniform(-spread, spread)))
