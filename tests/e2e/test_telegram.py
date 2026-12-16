"""The control plane as seen from the administrator's phone: the Telegram bot runs against the real API, with
only the chat itself played by the test. The system's notifications are handed to the bot as they come."""

from gpuops.telegram.bot import TelegramBot
from gpuops.telegram.transport import Button
from tests.e2e.conftest import E2E, MakeE2E
from tests.e2e.test_scheduling import LOCAL_FREE_GB
from tests.fakes import ChatUser

ADMIN = 1001


def on_phone(e2e: E2E) -> tuple[TelegramBot, ChatUser]:
    user = ChatUser()
    bot = TelegramBot(user, e2e.client, ADMIN)
    for notification in e2e.notifier.sent:
        bot.notify(notification)
    return bot, user


def buttons(user: ChatUser, label: str) -> list[Button]:
    return [b for _, _, rows in user.sent for row in rows for b in row if b.label == label]


def test_a_cloud_burst_is_approved_from_the_phone(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    e2e.submit(name="finetune-34b", estimated_vram_gb=LOCAL_FREE_GB + 30, allow_cloud=True, max_cost_per_hour=2.0)
    e2e.settle()
    bot, user = on_phone(e2e)

    [approve] = buttons(user, "Approve")
    user.presses(ADMIN, approve)
    bot.poll()
    e2e.settle()

    assert e2e.actions(status="pending") == []
    assert [n.kind for n in e2e.fleet() if n.kind == "cloud"] == ["cloud"]


def test_a_rejected_cloud_burst_rents_nothing(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    e2e.submit(name="finetune-34b", estimated_vram_gb=LOCAL_FREE_GB + 30, allow_cloud=True, max_cost_per_hour=2.0)
    e2e.settle()
    bot, user = on_phone(e2e)

    [reject] = buttons(user, "Reject")
    user.presses(ADMIN, reject)
    bot.poll()
    e2e.settle()

    assert [a.status for a in e2e.actions()] == ["rejected"]
    assert [n for n in e2e.fleet() if n.kind == "cloud"] == []


def test_a_question_typed_in_the_chat_is_answered_there(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(keeps_calling_tools=True)
    e2e.push_for(seconds=20, util=23.0, cpu=97.0)
    bot, user = on_phone(e2e)

    user.says(ADMIN, "Why is my training slow?")
    bot.poll()

    assert e2e.llm.calls > 0  # the agent was asked
    assert [chat for chat, _, _ in user.sent] == [ADMIN]
