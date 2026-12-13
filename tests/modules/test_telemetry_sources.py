"""The TelemetrySource contract, on the replay source. NVML and SSH sources join under the `hardware`
marker, since they need a real GPU or machine."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

from gpuops.node_agent.sources.replay import ReplaySource
from tests.modules.samples import batch

T0 = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def test_a_replay_yields_its_batches_in_order_then_none(tmp_path: Path) -> None:
    batches = [batch("ws", T0 + timedelta(seconds=2 * i), util=float(i)) for i in range(3)]
    path = tmp_path / "ws.jsonl"
    path.write_text("".join(b.model_dump_json() + "\n" for b in batches))

    source = ReplaySource(path)
    replayed = [source.sample() for _ in range(3)]

    assert replayed == batches
    assert source.sample() is None
    assert source.sample() is None  # stays exhausted
    source.close()
    source.close()  # closing twice is harmless


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "ws.jsonl"
    path.write_text("\n" + batch("ws", T0).model_dump_json() + "\n\n")

    source = ReplaySource(path)
    assert source.sample() == batch("ws", T0)
    assert source.sample() is None
