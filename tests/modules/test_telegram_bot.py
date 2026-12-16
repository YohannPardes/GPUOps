"""The Telegram bot on its own: the chat is played by ChatUser, the control plane by FakeControlPlaneApi.
Tests press the buttons the bot sent, by their label, without knowing what the buttons carry."""

from gpuops.domain.notifications import Notification
from gpuops.telegram.bot import TelegramBot
from gpuops.telegram.transport import Button
from tests.fakes import ChatUser, FakeControlPlaneApi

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
