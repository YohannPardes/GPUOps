"""The ChatTransport contract. TelegramBotApi runs it against a fake Telegram server (no network), and again
against the real Bot API under the `integration` marker, which needs TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."""

import itertools
import json
import os
from collections.abc import Callable
from typing import Any, Protocol

import httpx
import pytest

from gpuops.telegram.bot_api import TelegramBotApi
from gpuops.telegram.transport import Button, ChatTransport, Incoming
from tests.fakes import ChatUser

CHAT = 42


class User(Protocol):
    """Plays the person on the other side of the chat."""

    def says(self, chat_id: int, text: str) -> None: ...
    def presses(self, chat_id: int, button: Button) -> None: ...


class FakeTelegram:
    """Just enough of the Bot API: sendMessage, getUpdates with an offset, answerCallbackQuery."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.answered: list[str] = []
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
        if method == "sendMessage":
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


def bot_api() -> tuple[ChatTransport, User]:
    telegram = FakeTelegram()
    http = httpx.Client(transport=httpx.MockTransport(telegram.handle))
    return TelegramBotApi("123:token", http, poll_timeout_s=0), telegram


def recording() -> tuple[ChatTransport, User]:
    user = ChatUser()
    return user, user


@pytest.fixture(params=[bot_api, recording], ids=["bot_api", "recording"])
def chat(request: pytest.FixtureRequest) -> tuple[ChatTransport, User]:
    make: Callable[[], tuple[ChatTransport, User]] = request.param
    return make()


def test_nothing_arrives_until_the_user_writes(chat: tuple[ChatTransport, User]) -> None:
    transport, _ = chat
    assert transport.receive() == []


def test_texts_and_presses_arrive_in_order_and_only_once(chat: tuple[ChatTransport, User]) -> None:
    transport, user = chat
    user.says(CHAT, "hello")
    user.presses(CHAT, Button(label="Approve", data="yes-please"))

    assert transport.receive() == [Incoming(chat_id=CHAT, text="hello"), Incoming(chat_id=CHAT, data="yes-please")]
    assert transport.receive() == []

    user.says(CHAT, "again")
    assert transport.receive() == [Incoming(chat_id=CHAT, text="again")]


def test_sending_with_and_without_buttons_works(chat: tuple[ChatTransport, User]) -> None:
    transport, _ = chat
    transport.send(CHAT, "plain")
    transport.send(CHAT, "choose", [[Button(label="Approve", data="a"), Button(label="Reject", data="r")]])


def test_the_bot_api_sends_buttons_as_an_inline_keyboard_and_answers_presses() -> None:
    telegram = FakeTelegram()
    transport = TelegramBotApi("123:token", httpx.Client(transport=httpx.MockTransport(telegram.handle)), 0)

    transport.send(CHAT, "choose", [[Button(label="Approve", data="a"), Button(label="Reject", data="r")]])
    telegram.presses(CHAT, Button(label="Approve", data="a"))
    transport.receive()

    [message] = telegram.messages
    assert message["chat_id"] == CHAT and message["text"] == "choose"
    keyboard = message["reply_markup"]["inline_keyboard"]
    assert keyboard == [[{"text": "Approve", "callback_data": "a"}, {"text": "Reject", "callback_data": "r"}]]
    assert len(telegram.answered) == 1  # so the button stops spinning on the phone


@pytest.mark.integration
def test_the_real_bot_api_sends_a_message() -> None:
    transport = TelegramBotApi(os.environ["TELEGRAM_BOT_TOKEN"])
    transport.send(int(os.environ["TELEGRAM_CHAT_ID"]), "GPUOps integration test", [[Button(label="OK", data="ok")]])
    transport.receive()
