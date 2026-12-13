"""The notification router: every channel gets what reaches its lowest severity, e.g. Telegram from "info"
and ntfy (phone alerts) from "critical"."""

from gpuops.domain.monitoring import Severity
from gpuops.domain.notifications import Notification
from gpuops.notify.router import NotificationRouter
from tests.fakes import RecordingNotifier


def note(severity: Severity) -> Notification:
    return Notification(severity=severity, title=severity, text="something happened")


def test_each_channel_gets_what_reaches_its_lowest_severity() -> None:
    telegram, phone = RecordingNotifier(), RecordingNotifier()
    router = NotificationRouter([(telegram, "info"), (phone, "critical")])

    for severity in ("info", "warning", "critical"):
        router.notify(note(severity))

    assert [n.severity for n in telegram.sent] == ["info", "warning", "critical"]
    assert [n.severity for n in phone.sent] == ["critical"]


def test_a_notification_goes_out_unchanged() -> None:
    channel = RecordingNotifier()
    sent = Notification(severity="warning", title="t", text="x", node_id="n", action_ids=["a1"])

    NotificationRouter([(channel, "warning")]).notify(sent)

    assert channel.sent == [sent]


def test_no_channels_is_allowed() -> None:
    NotificationRouter([]).notify(note("critical"))
