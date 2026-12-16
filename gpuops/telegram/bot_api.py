"""The real chat transport: Telegram's Bot API over HTTPS, with long polling."""

import time
from collections.abc import Callable
from typing import Any

import httpx

from gpuops.telegram.transport import Button, ChatTransport, Incoming, TransportFailed

LIMIT = 4096  # the most characters one message may hold (Telegram counts UTF-16 units; plain text is close enough)


class TelegramBotApi(ChatTransport):
    """Sends with sendMessage and receives with getUpdates long polling (no webhook), each call waiting up to
    `poll_timeout_s` for news. Texts over Telegram's limit are split; buttons go under the last part."""

    def __init__(
        self,
        token: str,
        http: httpx.Client | None = None,
        poll_timeout_s: int = 30,
        max_wait_s: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """When Telegram rate-limits a call (HTTP 429), it is retried once after the wait Telegram asks for, if
        that wait is at most `max_wait_s`; a longer one fails at once, so the caller isn't held up."""
        self._url = f"https://api.telegram.org/bot{token}/"
        self._http = http or httpx.Client(timeout=poll_timeout_s + 10)
        self._poll_timeout_s = poll_timeout_s
        self._max_wait_s = max_wait_s
        self._sleep = sleep
        self._offset = 0  # getUpdates forgets every update below it

    def _call(self, method: str, **params: Any) -> Any:
        response = self._post(method, params)
        if response.status_code == 429:
            wait = response.json().get("parameters", {}).get("retry_after", 1)
            if wait <= self._max_wait_s:
                self._sleep(wait)
                response = self._post(method, params)
        if response.is_error:
            raise TransportFailed(f"{method}: Telegram answered {response.status_code}")
        return response.json()["result"]

    def _post(self, method: str, params: dict[str, Any]) -> httpx.Response:
        try:
            return self._http.post(self._url + method, json=params)
        except httpx.HTTPError as e:
            raise TransportFailed(f"{method}: {e}") from e

    def send(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> None:
        parts = [text[i : i + LIMIT] for i in range(0, len(text), LIMIT)] or [""]
        for part in parts[:-1]:
            self._call("sendMessage", chat_id=chat_id, text=part)
        params: dict[str, Any] = {"chat_id": chat_id, "text": parts[-1]}
        if buttons:  # under the last part, where the reader ends up
            keyboard = [[{"text": b.label, "callback_data": b.data} for b in row] for row in buttons]
            params["reply_markup"] = {"inline_keyboard": keyboard}
        self._call("sendMessage", **params)

    def receive(self) -> list[Incoming]:
        updates = self._call("getUpdates", offset=self._offset, timeout=self._poll_timeout_s)
        arrived = []
        for update in updates:
            self._offset = update["update_id"] + 1
            if message := update.get("message"):
                arrived.append(Incoming(chat_id=message["chat"]["id"], text=message.get("text")))
            elif query := update.get("callback_query"):
                self._stop_spinner(query["id"])
                arrived.append(Incoming(chat_id=query["message"]["chat"]["id"], data=query.get("data")))
        return arrived

    def _stop_spinner(self, query_id: str) -> None:
        """Telegram refuses this once a press is about 15 minutes old; the press itself still counts."""
        try:
            self._call("answerCallbackQuery", callback_query_id=query_id)
        except TransportFailed:
            pass
