from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from statistics import mean

from evaluation.generator import generate, write_jsonl
from evaluation.scenario import GpuLoad, NodeLoad
from gpuops.node_agent.sources.replay import ReplaySource
from tests.modules.evaluation_world import FLEET

END = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
SERVER = next(n for n in FLEET.nodes if len(n.gpus) == 2)


def batches(load: NodeLoad, seed: int = 0, duration_s: int = 600, every_s: int = 5) -> list:  # type: ignore[type-arg]
    return generate(load, SERVER, FLEET.gpu_models, END, duration_s, every_s, seed)


def test_samples_every_gpu_at_a_steady_pace_up_to_the_end() -> None:
    out = batches(NodeLoad(node_id=SERVER.id))
    assert len(out) == 600 // 5
    assert all(later.collected_at - earlier.collected_at == timedelta(seconds=5) for earlier, later in pairwise(out))
    assert END - timedelta(seconds=5) <= out[-1].collected_at <= END
    assert all(b.node_id == SERVER.id and [g.index for g in b.gpus] == [0, 1] for b in out)


def test_listed_gpus_follow_their_load_and_the_others_idle() -> None:
    hot = GpuLoad(index=0, utilization_pct=98, temperature_c=89, power_pct=80, throttle_reasons=["hw_thermal_slowdown"])
    out = batches(NodeLoad(node_id=SERVER.id, cpu_pct=70, gpus=[hot]))
    gpu0, gpu1 = [g for b in out for g in b.gpus if g.index == 0], [g for b in out for g in b.gpus if g.index == 1]
    limit = FLEET.gpu_models[SERVER.gpus[0].model].power_limit_w
    assert abs(mean(g.temperature_c for g in gpu0) - 89) < 2
    assert abs(mean(g.utilization_pct for g in gpu0) - 98) < 2
    assert abs(mean(g.power_w for g in gpu0) - 0.8 * limit) < 0.05 * limit
    assert all(g.throttle_reasons == ["hw_thermal_slowdown"] for g in gpu0)
    assert mean(g.utilization_pct for g in gpu1) < 15 and all(not g.throttle_reasons for g in gpu1)
    assert abs(mean(b.system.cpu_pct for b in out) - 70) < 3


def test_a_leak_grows_memory_but_never_past_the_card() -> None:
    vram_mb = FLEET.gpu_models[SERVER.gpus[0].model].vram_gb * 1024
    leak = GpuLoad(index=0, memory_used_gb=2, memory_growth_gb_per_min=1)
    gpu0 = [g for b in batches(NodeLoad(node_id=SERVER.id, gpus=[leak])) for g in b.gpus if g.index == 0]
    assert gpu0[-1].memory_used_mb - gpu0[0].memory_used_mb > 8 * 1024  # about 10 GB over 10 minutes
    flood = GpuLoad(index=0, memory_used_gb=20, memory_growth_gb_per_min=5)
    gpu0 = [g for b in batches(NodeLoad(node_id=SERVER.id, gpus=[flood])) for g in b.gpus if g.index == 0]
    assert all(g.memory_used_mb <= g.memory_total_mb == vram_mb for g in gpu0)


def test_a_silent_node_reports_nothing_after_it_goes_quiet() -> None:
    out = batches(NodeLoad(node_id=SERVER.id, silent_after_s=120))
    assert out and out[-1].collected_at <= END - timedelta(seconds=600 - 120)


def test_the_noise_depends_only_on_the_seed() -> None:
    load = NodeLoad(node_id=SERVER.id, gpus=[GpuLoad(index=0, utilization_pct=50)])
    assert batches(load, seed=1) == batches(load, seed=1)
    assert batches(load, seed=1) != batches(load, seed=2)


def test_written_batches_replay_as_they_were(tmp_path: Path) -> None:
    out = batches(NodeLoad(node_id=SERVER.id), duration_s=60)
    write_jsonl(out, tmp_path / "node.jsonl")
    source = ReplaySource(tmp_path / "node.jsonl", SERVER.id)
    replayed = list(iter(source.sample, None))
    source.close()
    assert replayed == out
