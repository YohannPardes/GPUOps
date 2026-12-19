"""The ChatTransport contract. TelegramBotApi runs it against a fake Telegram server (no network), and again
against the real Bot API under the `integration` marker, which needs TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_CHAT_ID."""

import itertools
import json
import os
from collections.abc import Callable
from typing import Any, Protocol

import httpx
import pytest

from gpuops.telegram.bot_api import TelegramBotApi
from gpuops.telegram.transport import Button, ChatTransport, Incoming, TransportFailed
from tests.fakes import ChatUser

CHAT = 42
TELEGRAM_LIMIT = 4096  # the most characters one Telegram message may hold


class User(Protocol):
    """Plays the person on the other side of the chat."""

    def says(self, chat_id: int, text: str) -> None: ...
    def presses(self, chat_id: int, button: Button) -> None: ...


class FakeTelegram:
    """Just enough of the Bot API: sendMessage, getUpdates with an offset, answerCallbackQuery."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.answered: list[str] = []
        self.refusing: dict[str, int] = {}  # method -> the HTTP status it answers instead
        self.throttling: list[int] = []  # retry_after of each 429 the next calls get, one per call
        self._updates: list[dict[str, Any]] = []
        self._ids = itertools.count(1)

    def says(self, chat_id: int, text: str) -> None:
        self._updates.append({"update_id": next(self._ids), "message": {"chat": {"id": chat_id}, "text": text}})

    def presses(self, chat_id: int, button: Button) -> None:
        query = {"id": f"q{len(self._updates)}", "data": button.data, "message": {"chat": {"id": chat_id}}}
        self._updates.append({"update_id": next(self._ids), "callback_query": query})

    def handle(self, request: httpx.Request) -> httpx.Response:
        method = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content) if request.content else dict(request.url.params)
        if self.throttling:
            retry_after = self.throttling.pop(0)
            return httpx.Response(429, json={"ok": False, "parameters": {"retry_after": retry_after}})
        if method in self.refusing:
            return httpx.Response(self.refusing[method], json={"ok": False})
        if method == "sendMessage":
            if len(body["text"]) > TELEGRAM_LIMIT:
                return httpx.Response(400, json={"ok": False, "description": "message is too long"})
            self.messages.append(body)
            return httpx.Response(200, json={"ok": True, "result": {}})
        if method == "getUpdates":
            offset = int(body.get("offset", 0))
            self._updates = [u for u in self._updates if u["update_id"] >= offset]  # confirmed ones are gone
            return httpx.Response(200, json={"ok": True, "result": self._updates})
        if method == "answerCallbackQuery":
            self.answered.append(body["callback_query_id"])
            return httpx.Response(200, json={"ok": True, "result": True})
        return httpx.Response(404, json={"ok": False})


Chat = tuple[ChatTransport, User, Callable[[], list[str]]]  # the last one lists the texts that reached the chat


def fake_bot_api(slept: list[float] | None = None) -> tuple[TelegramBotApi, FakeTelegram]:
    """`slept` collects the waits the transport asks for, instead of sleeping."""
    telegram, waits = FakeTelegram(), slept if slept is not None else []
    http = httpx.Client(transport=httpx.MockTransport(telegram.handle))
    return TelegramBotApi("123:token", http, poll_timeout_s=0, sleep=waits.append), telegram


def bot_api() -> Chat:
    transport, telegram = fake_bot_api()
    return transport, telegram, lambda: [m["text"] for m in telegram.messages]


def recording() -> Chat:
    user = ChatUser()
    return user, user, lambda: [text for _, text, _ in user.sent]


@pytest.fixture(params=[bot_api, recording], ids=["bot_api", "recording"])
def chat(request: pytest.FixtureRequest) -> Chat:
    make: Callable[[], Chat] = request.param
    return make()


def test_nothing_arrives_until_the_user_writes(chat: Chat) -> None:
    transport, _, _ = chat
    assert transport.receive() == []


def test_texts_and_presses_arrive_in_order_and_only_once(chat: Chat) -> None:
    transport, user, _ = chat
    user.says(CHAT, "hello")
    user.presses(CHAT, Button(label="Approve", data="yes-please"))

    assert transport.receive() == [Incoming(chat_id=CHAT, text="hello"), Incoming(chat_id=CHAT, data="yes-please")]
    assert transport.receive() == []

    user.says(CHAT, "again")
    assert transport.receive() == [Incoming(chat_id=CHAT, text="again")]


def test_sending_with_and_without_buttons_works(chat: Chat) -> None:
    transport, _, delivered = chat
    transport.send(CHAT, "plain")
    transport.send(CHAT, "choose", [[Button(label="Approve", data="a"), Button(label="Reject", data="r")]])

    assert delivered() == ["plain", "choose"]


def test_a_long_text_arrives_whole(chat: Chat) -> None:
    transport, _, delivered = chat
    text = "".join(f"line {i}\n" for i in range(2000))  # about 18,000 characters

    transport.send(CHAT, text)

    assert "".join(delivered()) == text


# --- the Bot API's own promises ---


def test_the_bot_api_sends_buttons_as_an_inline_keyboard_and_answers_presses() -> None:
    transport, telegram = fake_bot_api()

    transport.send(CHAT, "choose", [[Button(label="Approve", data="a"), Button(label="Reject", data="r")]])
    telegram.presses(CHAT, Button(label="Approve", data="a"))
    transport.receive()

    [message] = telegram.messages
    assert message["chat_id"] == CHAT and message["text"] == "choose"
    keyboard = message["reply_markup"]["inline_keyboard"]
    assert keyboard == [[{"text": "Approve", "callback_data": "a"}, {"text": "Reject", "callback_data": "r"}]]
    assert len(telegram.answered) == 1  # so the button stops spinning on the phone


def test_a_long_text_is_split_under_telegrams_limit_with_the_buttons_under_the_last_part() -> None:
    transport, telegram = fake_bot_api()

    transport.send(CHAT, "x" * 10_000, [[Button(label="Approve", data="a")]])

    assert len(telegram.messages) > 1
    assert all(len(m["text"]) <= TELEGRAM_LIMIT for m in telegram.messages)
    assert ["reply_markup" in m for m in telegram.messages] == [False] * (len(telegram.messages) - 1) + [True]


def test_a_refused_send_is_a_transport_failure() -> None:
    transport, telegram = fake_bot_api()
    telegram.refusing["sendMessage"] = 500

    with pytest.raises(TransportFailed):
        transport.send(CHAT, "hello")


def test_an_unreachable_telegram_loses_nothing() -> None:
    transport, telegram = fake_bot_api()
    telegram.says(CHAT, "hello")
    telegram.refusing["getUpdates"] = 502

    with pytest.raises(TransportFailed):
        transport.receive()

    del telegram.refusing["getUpdates"]
    assert transport.receive() == [Incoming(chat_id=CHAT, text="hello")]


def test_a_press_too_old_to_answer_still_arrives_with_everything_before_it() -> None:
    transport, telegram = fake_bot_api()
    telegram.says(CHAT, "hello")
    telegram.presses(CHAT, Button(label="Approve", data="a"))
    telegram.refusing["answerCallbackQuery"] = 400  # Telegram's answer once a press is about 15 minutes old

    assert transport.receive() == [Incoming(chat_id=CHAT, text="hello"), Incoming(chat_id=CHAT, data="a")]


def test_a_short_rate_limit_is_waited_out_and_the_message_still_goes() -> None:
    slept: list[float] = []
    transport, telegram = fake_bot_api(slept)
    telegram.throttling = [2]

    transport.send(CHAT, "hello")

    assert slept == [2]
    assert [m["text"] for m in telegram.messages] == ["hello"]


def test_a_long_rate_limit_is_a_transport_failure_without_waiting() -> None:
    slept: list[float] = []
    transport, telegram = fake_bot_api(slept)
    telegram.throttling = [600]

    with pytest.raises(TransportFailed):
        transport.send(CHAT, "hello")
    assert slept == []


@pytest.mark.integration
def test_the_real_bot_api_sends_a_message() -> None:
    token, chat_id = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_ADMIN_CHAT_ID")
    if not (token and chat_id):
        pytest.skip("TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_CHAT_ID not set")
    TelegramBotApi(token).send(int(chat_id), "GPUOps integration test", [[Button(label="OK", data="ok")]])
