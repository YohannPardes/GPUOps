"""The monitor: recent telemetry in, alerts out for rules that notify, every anomaly returned."""

from datetime import timedelta
from typing import Any

from gpuops.domain.fleet import FleetDefaults
from gpuops.domain.monitoring import Condition, MonitoringRule
from gpuops.domain.notifications import Notification
from gpuops.monitoring.drafter import RuleDrafter
from gpuops.monitoring.monitor import Monitor
from gpuops.monitoring.rule_book import RuleBook, builtin_rules
from gpuops.notify.base import NotificationFailed, Notifier
from tests.fakes import (
    FailingNotifier,
    FakeClock,
    FakeLlm,
    InMemoryMetricsStore,
    InMemoryNodeStore,
    InMemoryRuleStore,
    RecordingNotifier,
)
from tests.modules.samples import batch, node

DEFAULTS = FleetDefaults(vram_reserve_gb=2, heartbeat_timeout_s=15)
HOT = Condition(metric="gpu_temperature_c", op=">", threshold=80, for_s=60)


class Setup:
    def __init__(
        self, *user_rules: MonitoringRule, notifier: Notifier | None = None, nodes: tuple[str, ...] = ("ws",)
    ) -> None:
        self.clock, self.metrics = FakeClock(), InMemoryMetricsStore()
        self.notifier = RecordingNotifier()
        self.nodes = InMemoryNodeStore(*(node(n) for n in nodes))
        self.rule_store = store = InMemoryRuleStore()
        for r in user_rules:
            store.save(r)
        rules = RuleBook(store, RuleDrafter(FakeLlm()), builtin_rules(DEFAULTS), self.nodes)
        self.monitor = Monitor(
            rules, self.metrics, self.nodes, notifier or self.notifier, self.clock, DEFAULTS.heartbeat_timeout_s
        )

    def report_for(self, seconds: int, nodes: tuple[str, ...] = ("ws",), **values: Any) -> None:
        for _ in range(0, seconds + 1, 2):
            for n in nodes:
                self.metrics.insert(batch(n, self.clock(), **values))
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


def test_samples_that_do_not_line_up_with_the_check_still_alert() -> None:
    s = Setup(user_rule("notify"))
    s.report_for(120, temp=85.0)
    s.clock.advance(1)

    assert [a.rule_id for a in s.monitor.check(set())] == ["hot"]


def test_a_rule_added_later_sees_the_history_already_stored() -> None:
    s = Setup(user_rule("notify"))
    s.report_for(400, temp=70.0)
    s.monitor.check(set())

    s.rule_store.save(
        user_rule("notify", id="warm", conditions=[HOT.model_copy(update={"threshold": 65, "for_s": 300})])
    )

    assert [a.rule_id for a in s.monitor.check(set())] == ["warm"]


def test_an_investigate_rule_is_returned_without_an_alert() -> None:
    s = Setup(user_rule("investigate"))
    s.report_for(90, temp=85.0)

    assert [a.rule_id for a in s.monitor.check(set())] == ["hot"]
    assert s.notifier.sent == []


class _DownOnce(Notifier):
    """Fails the first delivery, then records."""

    def __init__(self) -> None:
        self.sent: list[Notification] = []

    def notify(self, notification: Notification) -> None:
        if not self.sent and not hasattr(self, "_failed"):
            self._failed = True
            raise NotificationFailed("down")
        self.sent.append(notification)


def test_a_failed_alert_does_not_lose_the_others_or_the_anomalies() -> None:
    flaky = _DownOnce()
    s = Setup(user_rule("notify"), user_rule("investigate", id="look"), notifier=flaky, nodes=("ws", "lab"))
    s.report_for(90, nodes=("ws", "lab"), temp=85.0)

    anomalies = s.monitor.check(set())

    assert sorted((a.rule_id, a.node_id) for a in anomalies) == [
        ("hot", "lab"),
        ("hot", "ws"),
        ("look", "lab"),
        ("look", "ws"),
    ]
    assert len(flaky.sent) == 1  # the other node's alert still went out


def test_a_channel_that_stays_down_does_not_stop_monitoring() -> None:
    s = Setup(user_rule("notify"), notifier=FailingNotifier())
    s.report_for(90, temp=85.0)

    assert [a.rule_id for a in s.monitor.check(set())] == ["hot"]


def test_a_hot_node_gone_silent_only_raises_the_silence() -> None:
    s = Setup(user_rule("notify"))
    s.report_for(90, temp=85.0)
    s.monitor.check(set())

    s.clock.advance(timedelta(minutes=10).total_seconds())
    s.monitor.check(set())

    assert [n.rule_id for n in s.notifier.sent] == ["hot", "builtin-node-silent"]


def test_a_node_gone_silent_alerts_once() -> None:
    s = Setup()
    s.report_for(10)
    assert s.monitor.check(set()) == []

    for wait_s in (DEFAULTS.heartbeat_timeout_s + 5, 5, timedelta(hours=2).total_seconds()):
        s.clock.advance(wait_s)
        s.monitor.check(set())

    [alert] = s.notifier.sent
    assert (alert.node_id, alert.severity) == ("ws", "critical")


def test_a_node_never_heard_from_alerts_unless_it_is_not_expected_to_report() -> None:
    s = Setup(nodes=("ws",))
    s.nodes.upsert(node("rented", status="provisioning"))
    s.nodes.upsert(node("returned", status="stopped"))
    s.clock.advance(timedelta(minutes=1).total_seconds())

    s.monitor.check(set())

    assert [n.node_id for n in s.notifier.sent] == ["ws"]
