"""The control plane as seen from the administrator's phone: the chat bot runs against the real API, with
only the chat itself played by the test. The system's notifications are handed to the bot as they come.

The bot comes from the container like the rest of the system. Buttons are found by the word a person would
look for ("approve", "reject"), not by their exact label or what they carry."""

from gpuops.container import ChatBot, build_bot
from gpuops.domain.incidents import Answer
from tests.e2e.conftest import E2E, MakeE2E
from tests.e2e.test_scheduling import LOCAL_FREE_GB
from tests.fakes import ChatUser

ADMIN = 1001
QUESTION = "Why is my training slow?"


def on_phone(e2e: E2E) -> tuple[ChatBot, ChatUser]:
    user = ChatUser()
    bot = build_bot(user, e2e.client, ADMIN)
    for notification in e2e.notifier.sent:
        bot.notify(notification)
    return bot, user


def press(user: ChatUser, word: str) -> None:
    """Press the one button whose label says `word`."""
    [button] = [b for _, _, rows in user.sent for row in rows for b in row if word in b.label.lower()]
    user.presses(ADMIN, button)


def test_a_cloud_burst_is_approved_from_the_phone(make_e2e: MakeE2E) -> None:
    e2e = make_e2e()
    e2e.push(vram_used_gb=0.5)
    e2e.submit(name="finetune-34b", estimated_vram_gb=LOCAL_FREE_GB + 30, allow_cloud=True, max_cost_per_hour=2.0)
    e2e.settle()
    bot, user = on_phone(e2e)

    press(user, "approve")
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

    press(user, "reject")
    bot.poll()
    e2e.settle()

    assert [a.status for a in e2e.actions()] == ["rejected"]
    assert [n for n in e2e.fleet() if n.kind == "cloud"] == []


def test_a_question_typed_in_the_chat_is_answered_there(make_e2e: MakeE2E) -> None:
    e2e = make_e2e(keeps_calling_tools=True)
    e2e.push_for(seconds=20, util=23.0, cpu=97.0)
    # what the API answers to the same question: the chat must carry that answer, not an error
    response = e2e.client.post("/api/questions", json={"question": QUESTION})
    assert response.status_code == 200, response.text
    expected = Answer.model_validate(response.json()).answer
    bot, user = on_phone(e2e)

    user.says(ADMIN, QUESTION)
    bot.poll()

    [(chat, text, _)] = user.sent
    assert chat == ADMIN
    assert expected in text
