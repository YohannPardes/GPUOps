"""The rule engine: which rules fire on which telemetry. Pure: telemetry and time are passed in."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from gpuops.domain.monitoring import Condition, MonitoringRule
from gpuops.domain.telemetry import TelemetryBatch
from gpuops.monitoring.rule_engine import RuleEngine
from tests.modules.samples import batch

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def series(seconds: int, node: str = "ws", every_s: int = 2, **values: Any) -> list[TelemetryBatch]:
    """Samples every few seconds over the last `seconds`, up to NOW."""
    return [batch(node, NOW - timedelta(seconds=s), **values) for s in range(seconds, -1, -every_s)]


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
    return RuleEngine()


def test_a_condition_held_for_its_whole_window_fires_once_with_what_it_saw(engine: RuleEngine) -> None:
    [anomaly] = engine.evaluate([rule(HOT, severity="critical")], {"ws": series(90, temp=85.0)}, set(), NOW)

    assert (anomaly.rule_id, anomaly.node_id, anomaly.gpu_index) == ("r1", "ws", 0)
    assert anomaly.severity == "critical"
    assert anomaly.observed["gpu_temperature_c"] == 85.0
    assert anomaly.message


def test_a_condition_that_broke_inside_the_window_does_not_fire(engine: RuleEngine) -> None:
    telemetry = series(90, temp=85.0)
    telemetry[-10] = batch("ws", telemetry[-10].collected_at, temp=70.0)  # 20 seconds ago
    assert engine.evaluate([rule(HOT)], {"ws": telemetry}, set(), NOW) == []


def test_too_little_history_to_cover_the_window_does_not_fire(engine: RuleEngine) -> None:
    assert engine.evaluate([rule(HOT)], {"ws": series(30, temp=85.0)}, set(), NOW) == []


def test_all_conditions_must_hold(engine: RuleEngine) -> None:
    both = rule(STARVED, CPU_BOUND)
    assert engine.evaluate([both], {"ws": series(90, util=20.0, cpu=50.0)}, set(), NOW) == []
    assert len(engine.evaluate([both], {"ws": series(90, util=20.0, cpu=95.0)}, set(), NOW)) == 1


def test_a_rule_applies_only_to_its_node_and_gpu(engine: RuleEngine) -> None:
    telemetry = {"ws": series(90, temp=85.0), "lab": series(90, node="lab", temp=85.0)}
    assert [a.node_id for a in engine.evaluate([rule(HOT, node_id="lab")], telemetry, set(), NOW)] == ["lab"]
    assert engine.evaluate([rule(HOT, id="r2", gpu_index=1)], telemetry, set(), NOW) == []


def test_a_job_only_rule_waits_for_a_running_job(engine: RuleEngine) -> None:
    starved = rule(STARVED, only_while_job_running=True)
    assert engine.evaluate([starved], {"ws": series(90, util=5.0)}, busy_nodes=set(), now=NOW) == []
    assert len(engine.evaluate([starved], {"ws": series(90, util=5.0)}, busy_nodes={"ws"}, now=NOW)) == 1


def test_a_rule_that_fired_stays_quiet_until_its_cooldown_passes(engine: RuleEngine) -> None:
    hot = rule(HOT, cooldown_s=600)
    assert len(engine.evaluate([hot], {"ws": series(90, temp=85.0)}, set(), NOW)) == 1

    later = NOW + timedelta(seconds=300)
    still_hot = [batch("ws", later - timedelta(seconds=s), temp=85.0) for s in range(90, -1, -2)]
    assert engine.evaluate([hot], {"ws": still_hot}, set(), later) == []

    much_later = NOW + timedelta(seconds=601)
    still_hot = [batch("ws", much_later - timedelta(seconds=s), temp=85.0) for s in range(90, -1, -2)]
    assert len(engine.evaluate([hot], {"ws": still_hot}, set(), much_later)) == 1


@pytest.mark.parametrize(
    ("condition", "values", "fires"),
    [
        (Condition(metric="gpu_memory_used_pct", op=">=", threshold=95), dict(mem_mb=31500.0), True),  # 96%
        (Condition(metric="gpu_memory_used_pct", op=">=", threshold=95), dict(mem_mb=16384.0), False),
        (Condition(metric="gpu_throttled", op=">=", threshold=1), dict(throttle=["sw_thermal_slowdown"]), True),
        (Condition(metric="gpu_throttled", op=">=", threshold=1), dict(throttle=[]), False),
        (Condition(metric="cpu_pct", op="<=", threshold=20), dict(cpu=20.0), True),  # for_s 0: latest sample
    ],
)
def test_derived_metrics(engine: RuleEngine, condition: Condition, values: dict[str, Any], fires: bool) -> None:
    assert bool(engine.evaluate([rule(condition)], {"ws": series(10, **values)}, set(), NOW)) is fires


def test_a_silent_node_trips_the_heartbeat_rule(engine: RuleEngine) -> None:
    heartbeat = rule(Condition(metric="node_heartbeat_age_s", op=">", threshold=15), severity="critical")
    last_heard = [batch("ws", NOW - timedelta(seconds=40))]

    [anomaly] = engine.evaluate([heartbeat], {"ws": last_heard, "lab": series(10, node="lab")}, set(), NOW)
    assert (anomaly.node_id, anomaly.gpu_index) == ("ws", None)  # about the node, not a GPU
    assert anomaly.observed["node_heartbeat_age_s"] == 40

    never_heard = RuleEngine().evaluate([heartbeat], {"ws": []}, set(), NOW)
    assert [a.node_id for a in never_heard] == ["ws"]
