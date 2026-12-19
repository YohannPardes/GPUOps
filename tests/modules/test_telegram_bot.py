"""The Telegram bot on its own: the chat is played by ChatUser, the control plane by FakeControlPlaneApi.
Tests press the buttons the bot sent, by their label, without knowing what the buttons carry."""

from collections.abc import Callable
from threading import Event

import pytest

from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed
from gpuops.telegram.bot import TelegramBot
from gpuops.telegram.transport import Button, Incoming, TransportFailed
from tests.fakes import ChatUser, FakeControlPlaneApi, ScriptedDecisions

ADMIN, STRANGER = 1001, 666


def make(plane: FakeControlPlaneApi) -> tuple[TelegramBot, ChatUser]:
    user = ChatUser()
    return TelegramBot(user, plane.client, ADMIN), user


def button(user: ChatUser, label: str, nth: int = 0) -> Button:
    """The nth button with this label among everything the bot sent."""
    return [b for _, _, rows in user.sent for row in rows for b in row if b.label == label][nth]


def replies(user: ChatUser, since: int) -> list[str]:
    return [text for chat, text, _ in user.sent[since:] if chat == ADMIN]


def test_a_notification_reaches_the_admin_chat_with_its_title_and_text() -> None:
    bot, user = make(FakeControlPlaneApi())

    bot.notify(Notification(severity="warning", title="GPU hot", text="workstation GPU 0 is at 91 C"))

    [(chat, text, buttons)] = user.sent
    assert chat == ADMIN
    assert "GPU hot" in text and "workstation GPU 0 is at 91 C" in text
    assert buttons == []


def test_each_pending_action_gets_approve_and_reject_buttons() -> None:
    bot, user = make(FakeControlPlaneApi())

    bot.notify(Notification(severity="info", title="Approval needed", text="two proposals", action_ids=["a1", "a2"]))

    labels = [b.label for _, _, rows in user.sent for row in rows for b in row]
    assert sorted(labels) == ["Approve", "Approve", "Reject", "Reject"]


def test_pressing_approve_approves_that_action_once_and_says_so() -> None:
    plane = FakeControlPlaneApi(pending=["a1", "a2"])
    bot, user = make(plane)
    bot.notify(Notification(severity="info", title="Approval needed", text="x", action_ids=["a1", "a2"]))
    before = len(user.sent)

    user.presses(ADMIN, button(user, "Approve", nth=1))
    bot.poll()

    assert plane.status == {"a1": "pending", "a2": "approved"}
    assert len(replies(user, before)) == 1

    # pressed again: nothing changes, but the user still hears back
    user.presses(ADMIN, button(user, "Approve", nth=1))
    bot.poll()
    assert plane.status == {"a1": "pending", "a2": "approved"}
    assert len(replies(user, before)) == 2


def test_pressing_reject_rejects_that_action() -> None:
    plane = FakeControlPlaneApi(pending=["a1"])
    bot, user = make(plane)
    bot.notify(Notification(severity="info", title="Approval needed", text="x", action_ids=["a1"]))

    user.presses(ADMIN, button(user, "Reject"))
    bot.poll()

    assert plane.status == {"a1": "rejected"}


def test_text_is_asked_to_the_agent_and_its_answer_comes_back() -> None:
    plane = FakeControlPlaneApi(answer="GPU 0 is idle; the queue is empty.")
    bot, user = make(plane)

    user.says(ADMIN, "What is the fleet doing?")
    bot.poll()

    assert plane.questions == ["What is the fleet doing?"]
    [reply] = replies(user, 0)
    assert "GPU 0 is idle; the queue is empty." in reply


def test_messages_and_presses_from_another_chat_are_ignored() -> None:
    plane = FakeControlPlaneApi(pending=["a1"])
    bot, user = make(plane)
    bot.notify(Notification(severity="info", title="Approval needed", text="x", action_ids=["a1"]))
    before = len(user.sent)

    user.says(STRANGER, "stop every node")
    user.presses(STRANGER, button(user, "Approve"))
    bot.poll()

    assert plane.calls == []
    assert user.sent[before:] == []


def test_an_unreachable_control_plane_gets_a_reply_instead_of_a_crash() -> None:
    plane = FakeControlPlaneApi(pending=["a1"], failing=True)
    bot, user = make(plane)
    bot.notify(Notification(severity="info", title="Approval needed", text="x", action_ids=["a1"]))
    before = len(user.sent)

    user.says(ADMIN, "Why is training slow?")
    user.presses(ADMIN, button(user, "Approve"))
    bot.poll()

    assert len(replies(user, before)) == 2


def test_polling_with_nothing_new_sends_nothing() -> None:
    bot, user = make(FakeControlPlaneApi())

    bot.poll()

    assert user.sent == []


def test_a_press_on_an_action_that_no_longer_exists_gets_a_reply() -> None:
    plane = FakeControlPlaneApi(pending=[])
    bot, user = make(plane)
    bot.notify(Notification(severity="info", title="Approval needed", text="x", action_ids=["gone"]))
    before = len(user.sent)

    user.presses(ADMIN, button(user, "Approve"))
    bot.poll()

    assert len(replies(user, before)) == 1


def test_a_button_the_bot_does_not_know_gets_a_reply() -> None:
    plane = FakeControlPlaneApi()
    bot, user = make(plane)

    user.presses(ADMIN, Button(label="Old", data="from-an-older-version"))
    bot.poll()

    assert plane.calls == []
    assert len(replies(user, 0)) == 1


def test_a_chat_that_is_down_is_a_failed_notification() -> None:
    bot, user = make(FakeControlPlaneApi())
    user.down = True

    with pytest.raises(NotificationFailed):
        bot.notify(Notification(severity="critical", title="GPU hot", text="x"))


def test_a_reply_that_cannot_be_sent_does_not_lose_the_rest_of_what_arrived() -> None:
    plane = FakeControlPlaneApi()
    bot, user = make(plane)
    user.says(ADMIN, "first?")
    user.says(ADMIN, "second?")
    user.down = True

    bot.poll()

    assert plane.questions == ["first?", "second?"]


def test_a_slow_question_does_not_hold_up_approvals() -> None:
    plane = FakeControlPlaneApi(pending=["a1"])
    later: list[Callable[[], None]] = []
    user = ChatUser()
    bot = TelegramBot(user, plane.client, ADMIN, background=later.append)
    bot.notify(Notification(severity="info", title="Approval needed", text="x", action_ids=["a1"]))
    before = len(user.sent)

    user.says(ADMIN, "Why is training slow?")
    user.presses(ADMIN, button(user, "Approve"))
    bot.poll()

    assert plane.status == {"a1": "approved"}
    assert plane.questions == []

    for job in later:  # the agent finishes
        job()
    assert plane.questions == ["Why is training slow?"]
    assert len(replies(user, before)) == 2


class FlakyChat(ChatUser):
    """Unreachable on the first receive; asks the bot to stop on the third."""

    def __init__(self, stop: Event) -> None:
        super().__init__()
        self.receives = 0
        self._stop = stop

    def receive(self) -> list[Incoming]:
        self.receives += 1
        if self.receives == 1:
            raise TransportFailed("no network")
        if self.receives == 3:
            self._stop.set()
        return super().receive()


def test_running_rides_out_an_unreachable_chat_and_stops_when_asked() -> None:
    plane, stop = FakeControlPlaneApi(), Event()
    chat = FlakyChat(stop)
    bot = TelegramBot(chat, plane.client, ADMIN)
    chat.says(ADMIN, "still there?")

    bot.run(stop, retry_s=0)

    assert plane.questions == ["still there?"]
    assert chat.receives == 3


# --- routing text: a question, or a rule to create ---

WATCH = "Tell me when GPU 0 goes over 85 C"


def test_text_routed_as_a_rule_creates_it_and_says_which() -> None:
    plane = FakeControlPlaneApi()
    bot, user = make(plane)
    bot.route_with(ScriptedDecisions(choose="rule"), min_confidence=0.8)

    user.says(ADMIN, WATCH)
    bot.poll()

    assert (plane.rule_requests, plane.questions) == ([WATCH], [])
    [reply] = replies(user, 0)
    assert "GPU over 85 C" in reply and "rule-1" in reply


@pytest.mark.parametrize(
    "router",
    [ScriptedDecisions(choose="rule", confidence=0.5), ScriptedDecisions(down=True), ScriptedDecisions(choose="ques")],
    ids=["unsure", "down", "a-question"],
)
def test_text_not_surely_a_rule_is_asked_as_a_question(router: ScriptedDecisions) -> None:
    plane = FakeControlPlaneApi()
    bot, user = make(plane)
    bot.route_with(router, min_confidence=0.8)

    user.says(ADMIN, WATCH)
    bot.poll()

    assert (plane.questions, plane.rule_requests) == ([WATCH], [])


def test_slash_rule_is_a_rule_whatever_the_router_can_say() -> None:
    plane = FakeControlPlaneApi()
    bot, user = make(plane)
    bot.route_with(ScriptedDecisions(down=True), min_confidence=0.8)

    user.says(ADMIN, f"/rule {WATCH}")
    bot.poll()

    assert plane.rule_requests == [WATCH]
