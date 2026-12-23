"""The rule engine: which rules fire on which telemetry. Pure: telemetry and time are passed in."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gpuops.domain.monitoring import Condition, MonitoringRule
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.monitoring.rule_engine import RuleEngine
from tests.modules.samples import batch

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
MAX_GAP_S = 15  # samples further apart than this are a gap in the history


def series(
    seconds: int, node: str = "ws", every_s: int = 2, until: datetime = NOW, **values: Any
) -> list[TelemetryBatch]:
    """Samples every few seconds over the last `seconds`, up to `until`."""
    return [batch(node, until - timedelta(seconds=s), **values) for s in range(seconds, -1, -every_s)]


def rule(*conditions: Condition, **o: Any) -> MonitoringRule:
    return MonitoringRule(
        id=o.pop("id", "r1"),
        name="test rule",
        conditions=list(conditions),
        severity=o.pop("severity", "warning"),
        action="notify",
        created_by="user",
        **o,
    )


HOT = Condition(metric="gpu_temperature_c", op=">", threshold=80, for_s=60)
STARVED = Condition(metric="gpu_utilization_pct", op="<", threshold=30, for_s=60)
CPU_BOUND = Condition(metric="cpu_pct", op=">", threshold=90, for_s=60)


@pytest.fixture
def engine() -> RuleEngine:
    return RuleEngine(max_gap_s=MAX_GAP_S)


def test_a_condition_held_for_its_whole_window_fires_once_with_what_it_saw(engine: RuleEngine) -> None:
    [anomaly] = engine.evaluate([rule(HOT, severity="critical")], {"ws": series(90, temp=85.0)}, {}, NOW)

    assert (anomaly.rule_id, anomaly.node_id, anomaly.gpu_index) == ("r1", "ws", 0)
    assert anomaly.severity == "critical"
    assert anomaly.observed["gpu_temperature_c"] == 85.0
    assert anomaly.message


def test_samples_that_do_not_line_up_with_the_check_still_cover_the_window(engine: RuleEngine) -> None:
    hot = series(120, until=NOW - timedelta(seconds=1), temp=85.0)  # checked 1 s after the last sample

    assert len(engine.evaluate([rule(HOT)], {"ws": hot}, {}, NOW)) == 1


def test_a_condition_that_broke_inside_the_window_does_not_fire(engine: RuleEngine) -> None:
    telemetry = series(90, temp=85.0)
    telemetry[-10] = batch("ws", telemetry[-10].collected_at, temp=70.0)  # 20 seconds ago
    assert engine.evaluate([rule(HOT)], {"ws": telemetry}, {}, NOW) == []


def test_too_little_history_to_cover_the_window_does_not_fire(engine: RuleEngine) -> None:
    assert engine.evaluate([rule(HOT)], {"ws": series(30, temp=85.0)}, {}, NOW) == []


def test_old_readings_do_not_fire(engine: RuleEngine) -> None:
    went_quiet = series(90, until=NOW - timedelta(minutes=10), temp=85.0)
    instant = rule(Condition(metric="gpu_temperature_c", op=">", threshold=80))

    assert engine.evaluate([rule(HOT), instant], {"ws": went_quiet}, {}, NOW) == []


def test_a_gap_in_the_history_breaks_the_window(engine: RuleEngine) -> None:
    hot = [
        b
        for b in series(90, temp=85.0)
        if not NOW - timedelta(seconds=50) < b.collected_at < NOW - timedelta(seconds=20)
    ]

    assert engine.evaluate([rule(HOT)], {"ws": hot}, {}, NOW) == []


def test_all_conditions_must_hold(engine: RuleEngine) -> None:
    both = rule(STARVED, CPU_BOUND)
    assert engine.evaluate([both], {"ws": series(90, util=20.0, cpu=50.0)}, {}, NOW) == []
    assert len(engine.evaluate([both], {"ws": series(90, util=20.0, cpu=95.0)}, {}, NOW)) == 1


def test_a_rule_applies_only_to_its_node(engine: RuleEngine) -> None:
    telemetry = {"ws": series(90, temp=85.0), "lab": series(90, node="lab", temp=85.0)}
    assert [a.node_id for a in engine.evaluate([rule(HOT, node_id="lab")], telemetry, {}, NOW)] == ["lab"]


def two_gpus(seconds: int, gpu0: dict[str, Any], gpu1: dict[str, Any]) -> list[TelemetryBatch]:
    return [batch("ws", NOW - timedelta(seconds=s), gpus={0: gpu0, 1: gpu1}) for s in range(seconds, -1, -2)]


def test_each_gpu_is_checked_on_its_own(engine: RuleEngine) -> None:
    telemetry = {"ws": two_gpus(90, gpu0={"temp": 60.0}, gpu1={"temp": 85.0})}

    assert [a.gpu_index for a in engine.evaluate([rule(HOT)], telemetry, {}, NOW)] == [1]
    assert len(engine.evaluate([rule(HOT, id="only-1", gpu_index=1)], telemetry, {}, NOW)) == 1
    assert engine.evaluate([rule(HOT, id="only-0", gpu_index=0)], telemetry, {}, NOW) == []


def test_a_job_only_rule_waits_for_a_job_on_that_gpu(engine: RuleEngine) -> None:
    starved = rule(STARVED, only_while_job_running=True)
    telemetry = {"ws": two_gpus(90, gpu0={"util": 5.0}, gpu1={"util": 5.0})}

    assert engine.evaluate([starved], telemetry, busy_since={}, now=NOW) == []
    assert [
        a.gpu_index
        for a in engine.evaluate([starved], telemetry, busy_since={("ws", 0): NOW - timedelta(seconds=60)}, now=NOW)
    ] == [0]


def test_a_job_only_rule_does_not_count_the_time_before_the_job(engine: RuleEngine) -> None:
    starved = rule(STARVED, only_while_job_running=True)
    idle_before = {"ws": series(300, util=5.0)}
    just_started = {("ws", 0): NOW - timedelta(seconds=59)}

    assert engine.evaluate([starved], idle_before, just_started, NOW) == []


def test_a_condition_that_keeps_holding_fires_once(engine: RuleEngine) -> None:
    hot = rule(HOT, cooldown_s=600)
    fired = [
        engine.evaluate([hot], {"ws": series(90, until=at, temp=85.0)}, {}, at)
        for at in (NOW, NOW + timedelta(seconds=300), NOW + timedelta(seconds=601), NOW + timedelta(hours=3))
    ]

    assert [len(f) for f in fired] == [1, 0, 0, 0]


def test_a_condition_that_comes_back_fires_again_once_its_cooldown_has_passed(engine: RuleEngine) -> None:
    hot = rule(HOT, cooldown_s=600)

    def check(after_s: int, temp: float) -> int:
        at = NOW + timedelta(seconds=after_s)
        return len(engine.evaluate([hot], {"ws": series(90, until=at, temp=temp)}, {}, at))

    assert check(0, 85.0) == 1
    assert check(100, 60.0) == 0  # cooled down
    assert check(200, 85.0) == 0  # back, but too soon after the last alert
    assert check(601, 85.0) == 1


@pytest.mark.parametrize(
    ("condition", "values", "fires"),
    [
        (Condition(metric="gpu_memory_used_pct", op=">=", threshold=95), dict(mem_mb=31500.0), True),  # 96%
        (Condition(metric="gpu_memory_used_pct", op=">=", threshold=95), dict(mem_mb=16384.0), False),
        (Condition(metric="gpu_throttled", op=">=", threshold=1), dict(throttle=["sw_thermal_slowdown"]), True),
        (Condition(metric="gpu_throttled", op=">=", threshold=1), dict(throttle=[]), False),
        (Condition(metric="cpu_pct", op="<=", threshold=20), dict(cpu=20.0), True),  # for_s 0: latest sample
        (Condition(metric="ram_used_pct", op="<", threshold=30), {}, True),  # 16000 of 65536 MB
        (Condition(metric="ram_used_pct", op=">", threshold=30), {}, False),
        (Condition(metric="gpu_power_w", op=">=", threshold=300), {}, True),
    ],
)
def test_derived_metrics(engine: RuleEngine, condition: Condition, values: dict[str, Any], fires: bool) -> None:
    assert bool(engine.evaluate([rule(condition)], {"ws": series(10, **values)}, {}, NOW)) is fires


def test_a_silent_node_trips_the_heartbeat_rule(engine: RuleEngine) -> None:
    heartbeat = rule(Condition(metric="node_heartbeat_age_s", op=">", threshold=15), severity="critical")
    last_heard = [batch("ws", NOW - timedelta(seconds=40))]

    [anomaly] = engine.evaluate([heartbeat], {"ws": last_heard, "lab": series(10, node="lab")}, {}, NOW)
    assert (anomaly.node_id, anomaly.gpu_index) == ("ws", None)  # about the node, not a GPU
    assert anomaly.observed["node_heartbeat_age_s"] == 40
    assert anomaly.started_at == last_heard[0].collected_at  # silent since its last sample

    never_heard = RuleEngine(max_gap_s=MAX_GAP_S).evaluate([heartbeat], {"ws": []}, {}, NOW)
    assert [a.node_id for a in never_heard] == ["ws"]
