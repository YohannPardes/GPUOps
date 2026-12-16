"""The monitor: recent telemetry in, alerts out for rules that notify, every anomaly returned."""

from datetime import timedelta
from typing import Any

from gpuops.domain.fleet import FleetDefaults
from gpuops.domain.monitoring import Condition, MonitoringRule
from gpuops.monitoring.drafter import RuleDrafter
from gpuops.monitoring.monitor import Monitor
from gpuops.monitoring.rule_book import RuleBook, builtin_rules
from tests.fakes import FakeClock, FakeLlm, InMemoryMetricsStore, InMemoryRuleStore, RecordingNotifier
from tests.modules.samples import batch

DEFAULTS = FleetDefaults(vram_reserve_gb=2, heartbeat_timeout_s=15)
HOT = Condition(metric="gpu_temperature_c", op=">", threshold=80, for_s=60)


class Setup:
    def __init__(self, *user_rules: MonitoringRule) -> None:
        self.clock, self.metrics, self.notifier = FakeClock(), InMemoryMetricsStore(), RecordingNotifier()
        store = InMemoryRuleStore()
        for r in user_rules:
            store.save(r)
        rules = RuleBook(store, RuleDrafter(FakeLlm()), builtin_rules(DEFAULTS))
        self.monitor = Monitor(rules, self.metrics, ["ws"], self.notifier, self.clock)

    def report_for(self, seconds: int, **values: Any) -> None:
        for _ in range(0, seconds + 1, 2):
            self.metrics.insert(batch("ws", self.clock(), **values))
            self.clock.advance(2)
        self.clock.advance(-2)  # the last sample is "now"


def user_rule(action: str, **o: Any) -> MonitoringRule:
    return MonitoringRule.model_validate(
        dict(id="hot", name="GPU hot", conditions=[HOT], severity="warning", action=action, created_by="user") | o
    )


def test_a_healthy_node_raises_nothing() -> None:
    s = Setup(user_rule("notify"))
    s.report_for(90, temp=60.0)

    assert s.monitor.check(set()) == []
    assert s.notifier.sent == []


def test_a_notify_rule_that_fires_sends_one_alert_about_its_rule_and_node() -> None:
    s = Setup(user_rule("notify"))
    s.report_for(90, temp=85.0)

    [anomaly] = s.monitor.check(set())

    [alert] = s.notifier.sent
    assert anomaly.rule_id == "hot"
    assert (alert.rule_id, alert.node_id, alert.severity) == ("hot", "ws", "warning")
    assert alert.title and alert.text


def test_an_investigate_rule_is_returned_without_an_alert() -> None:
    s = Setup(user_rule("investigate"))
    s.report_for(90, temp=85.0)

    assert [a.rule_id for a in s.monitor.check(set())] == ["hot"]
    assert s.notifier.sent == []


def test_a_node_gone_silent_alerts_once() -> None:
    s = Setup()
    s.report_for(10)
    assert s.monitor.check(set()) == []

    s.clock.advance(DEFAULTS.heartbeat_timeout_s + 5)
    s.monitor.check(set())
    s.clock.advance(5)
    s.monitor.check(set())

    [alert] = s.notifier.sent
    assert (alert.node_id, alert.severity) == ("ws", "critical")


def test_a_declared_node_never_heard_from_alerts() -> None:
    s = Setup()
    s.clock.advance(timedelta(minutes=1).total_seconds())

    s.monitor.check(set())

    assert [n.node_id for n in s.notifier.sent] == ["ws"]
