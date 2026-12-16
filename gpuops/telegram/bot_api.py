"""The real chat transport: Telegram's Bot API over HTTPS, with long polling."""

from typing import Any

import httpx

from gpuops.telegram.transport import Button, ChatTransport, Incoming, TransportFailed

LIMIT = 4096  # the most characters one message may hold (Telegram counts UTF-16 units; plain text is close enough)


class TelegramBotApi(ChatTransport):
    def __init__(self, token: str, http: httpx.Client | None = None, poll_timeout_s: int = 30) -> None:
        self._url = f"https://api.telegram.org/bot{token}/"
        self._http = http or httpx.Client(timeout=poll_timeout_s + 10)
        self._poll_timeout_s = poll_timeout_s
        self._offset = 0  # getUpdates forgets every update below it

    def _call(self, method: str, **params: Any) -> Any:
        try:
            response = self._http.post(self._url + method, json=params)
            response.raise_for_status()
            return response.json()["result"]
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
