"""The real chat transport: Telegram's Bot API over HTTPS, with long polling."""

import httpx

from gpuops.telegram.transport import Button, ChatTransport, Incoming


class TelegramBotApi(ChatTransport):
    def __init__(self, token: str, http: httpx.Client | None = None, poll_timeout_s: int = 30) -> None:
        raise NotImplementedError

    def send(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> None:
        raise NotImplementedError

    def receive(self) -> list[Incoming]:
        raise NotImplementedError
