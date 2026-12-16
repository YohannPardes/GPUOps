"""The real chat transport: Telegram's Bot API over HTTPS, with long polling."""

from typing import Any

import httpx

from gpuops.telegram.transport import Button, ChatTransport, Incoming


class TelegramBotApi(ChatTransport):
    def __init__(self, token: str, http: httpx.Client | None = None, poll_timeout_s: int = 30) -> None:
        self._url = f"https://api.telegram.org/bot{token}/"
        self._http = http or httpx.Client(timeout=poll_timeout_s + 10)
        self._poll_timeout_s = poll_timeout_s
        self._offset = 0  # getUpdates forgets every update below it

    def _call(self, method: str, **params: Any) -> Any:
        response = self._http.post(self._url + method, json=params)
        response.raise_for_status()
        return response.json()["result"]

    def send(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> None:
        params: dict[str, Any] = {"chat_id": chat_id, "text": text}
        if buttons:
            keyboard = [[{"text": b.label, "callback_data": b.data} for b in row] for row in buttons]
            params["reply_markup"] = {"inline_keyboard": keyboard}
        self._call("sendMessage", **params)

    def receive(self) -> list[Incoming]:
        arrived = []
        for update in self._call("getUpdates", offset=self._offset, timeout=self._poll_timeout_s):
            self._offset = update["update_id"] + 1
            if message := update.get("message"):
                arrived.append(Incoming(chat_id=message["chat"]["id"], text=message.get("text")))
            elif query := update.get("callback_query"):
                self._call("answerCallbackQuery", callback_query_id=query["id"])  # stops the button's spinner
                arrived.append(Incoming(chat_id=query["message"]["chat"]["id"], data=query.get("data")))
        return arrived
