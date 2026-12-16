"""Notification channels. Every Notifier passes the same contract; then the router's and ntfy's own promises.
The router sends each channel what reaches its lowest severity, e.g. Telegram from "info", ntfy from "critical"."""

import os
from collections.abc import Callable, Iterator
from email.header import decode_header, make_header

import httpx
import pytest

from gpuops.domain.monitoring import Severity
from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed, Notifier
from gpuops.notify.ntfy import NtfyNotifier
from gpuops.notify.router import NotificationRouter
from gpuops.telegram.bot import TelegramBot
from tests.fakes import ChatUser, FailingNotifier, FakeControlPlaneApi, RecordingNotifier

Delivered = Callable[[], list[str]]  # the texts that reached the far end


def note(severity: Severity, title: str = "GPU hot") -> Notification:
    return Notification(severity=severity, title=title, text="something happened")


def fake_ntfy(status: int = 200) -> tuple[NtfyNotifier, list[httpx.Request]]:
    """An ntfy server on an in-process transport; returns the notifier and the requests it received."""
    received: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(status)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return NtfyNotifier("https://ntfy.example/gpuops", client=client), received


@pytest.fixture(params=["router", "ntfy", "telegram"])
def channel(request: pytest.FixtureRequest) -> Iterator[tuple[Notifier, Delivered]]:
    if request.param == "router":
        recording = RecordingNotifier()
        yield NotificationRouter([(recording, "info")]), lambda: [f"{n.title} {n.text}" for n in recording.sent]
    elif request.param == "telegram":
        chat = ChatUser()
        yield TelegramBot(chat, FakeControlPlaneApi().client, admin_chat_id=1), lambda: [t for _, t, _ in chat.sent]
    else:
        ntfy, received = fake_ntfy()
        yield ntfy, lambda: [f"{_title(r)} {r.content.decode()}" for r in received]


def _title(request: httpx.Request) -> str:
    """The Title header as ntfy reads it: plain ASCII, or RFC 2047 encoded."""
    return str(make_header(decode_header(request.headers.get("Title", ""))))


# --- the Notifier contract ---


def test_a_notification_is_delivered_with_its_title_and_text(channel: tuple[Notifier, Delivered]) -> None:
    notifier, delivered = channel

    notifier.notify(note("critical", title="Node ws silent"))

    [text] = delivered()
    assert "Node ws silent" in text and "something happened" in text


def test_a_title_beyond_ascii_arrives_intact(channel: tuple[Notifier, Delivered]) -> None:
    notifier, delivered = channel

    notifier.notify(note("warning", title="GPU above 85°C 🔥"))

    [text] = delivered()
    assert "GPU above 85°C 🔥" in text


# --- the router ---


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


def test_a_channel_that_is_down_does_not_stop_the_others_but_is_reported() -> None:
    phone = RecordingNotifier()
    router = NotificationRouter([(FailingNotifier(), "info"), (phone, "critical")])

    with pytest.raises(NotificationFailed):
        router.notify(note("critical"))

    assert len(phone.sent) == 1


# --- ntfy ---


def test_ntfy_rings_louder_for_higher_severity() -> None:
    ntfy, received = fake_ntfy()
    for severity in ("info", "warning", "critical"):
        ntfy.notify(note(severity))

    priorities = [int(r.headers["Priority"]) for r in received]
    assert priorities == sorted(priorities) and len(set(priorities)) == 3


def test_ntfy_refusing_the_message_is_a_failed_notification() -> None:
    ntfy, _ = fake_ntfy(status=500)
    with pytest.raises(NotificationFailed):
        ntfy.notify(note("critical"))


@pytest.mark.integration
def test_ntfy_for_real() -> None:
    """Set NTFY_TOPIC_URL (e.g. https://ntfy.sh/<your-topic>) and watch your phone."""
    url = os.environ.get("NTFY_TOPIC_URL") or pytest.skip("NTFY_TOPIC_URL not set")
    NtfyNotifier(url, os.environ.get("NTFY_TOKEN")).notify(note("info", title="GPUOps integration test"))
