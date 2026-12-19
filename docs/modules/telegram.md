# Telegram module (`gpuops/telegram`)

The administrator's phone link to GPUOps. The bot posts reports and approval requests, turns Approve / Reject presses into API calls, and passes typed questions to the agent.

The bot is an **HTTP client of the control plane**: it calls the public API and nothing inside it. It is also a `Notifier`, so the notification router can hand it notifications directly.

## Files

| File | Holds |
| --- | --- |
| `transport.py` | `ChatTransport` ABC, `Button`, `Incoming`, `TransportFailed` |
| `bot_api.py` | `TelegramBotApi`, the real transport (Telegram Bot API over HTTPS) |
| `bot.py` | `TelegramBot`, plus the `Api` / `ApiResponse` protocols for its HTTP client |

## Public interface

### `ChatTransport` (ABC)
- `send(chat_id, text, buttons=None)`: sends a message of any length, with rows of `Button`s under it.
- `receive() -> list[Incoming]`: returns what arrived since the last call, oldest first, each item once. It may wait a little for news.
- Both raise `TransportFailed` when the service refuses the call or can't be reached. A failed `receive` loses nothing: the items it didn't return come back on a later call.
- `Incoming` has `chat_id` plus either `text` (something typed) or `data` (a button press).
- Implementations: `TelegramBotApi`, and `ChatUser` in `tests/fakes.py`.

### `TelegramBotApi(token, http=None, poll_timeout_s=30, max_wait_s=5.0, sleep=time.sleep)`
- **Sending:** uses `sendMessage`. Texts over 4,096 characters are split, and the buttons go under the last part. Buttons become an `inline_keyboard` whose `callback_data` is `Button.data`.
- **Receiving:** uses `getUpdates` long polling, waiting up to `poll_timeout_s`. It does not use webhooks. Each press is acknowledged with `answerCallbackQuery` so the button stops spinning. Action ids are 32 hex characters (`ActionService`), so `approve:<id>` fits Telegram's 64-byte `callback_data` limit. If Telegram refuses that, which happens for presses about 15 minutes old, the press is still delivered.
- **Rate limits:** on an HTTP 429, the call is retried once after Telegram's `retry_after`, but only if that wait is at most `max_wait_s`. A longer wait raises `TransportFailed` straight away.
- **HTTP client:** the default `httpx.Client` timeout is `poll_timeout_s + 10` seconds.

### `TelegramBot(transport, api, admin_chat_id, background=run_inline)`
- **Who it talks to:** it only talks to `admin_chat_id`. Messages and presses from any other chat are ignored.
- **`notify(notification)`:** sends `icon title`, then the text, then `Node: …` when there is a node. Each `action_id` gets an Approve / Reject pair whose button data is `approve:<id>` / `reject:<id>`. If the transport fails, it raises `NotificationFailed`, which is what the `Notifier` contract says.
- **`poll()`:** handles one batch from `receive()`.
  - A press calls `POST /api/actions/{id}/approve|reject`. The bot replies "approved/rejected" on 200, "already decided" on 409 and "no longer exists" on 404.
  - Unknown button data gets the reply "That button is out of date."
  - Text is sent to `POST /api/questions`. The bot replies with `Answer.answer`, plus "Incident filed: <id>" when `related_incident_id` is set.
  - Text the `routing` decision chain is sure asks to watch for something, or that starts with `/rule`, goes to `POST /api/rules/from-text` instead. The bot replies with the new rule's name and id. `build_system` gives the bot that chain through `route_with`.
  - Any other API failure is logged, and the user gets "Sorry, GPUOps could not handle that."
  - A reply that can't be sent is logged, and the rest of the batch is still handled.
  - `poll()` raises `TransportFailed` only when `receive()` failed.
- **`background`:** questions go through this runner, for example `ThreadPoolExecutor(4).submit`, so presses aren't held up behind a slow agent run. The default runs them inline.
- **`run(stop, retry_s=5.0)`:** calls `poll()` until the `threading.Event` is set. While Telegram is unreachable, it waits `retry_s` between attempts.
- **API client (`api`):** anything with `post(url, json=...)` that returns `.status_code` and `.json()`. That's `httpx.Client` with a `base_url`, or FastAPI's `TestClient`.

## Setup

1. Create a bot with @BotFather and keep its token.
2. Send the bot any message from your own **private** chat. Open `https://api.telegram.org/bot<token>/getUpdates` and read `message.chat.id`; that number is `admin_chat_id`. Use a private chat because the check is per chat: in a group, every member could approve.
3. The bot uses long polling, so the bot must have no webhook set. Telegram refuses `getUpdates` while a webhook is active.
4. Run one bot per token. Two pollers on the same token compete for updates.

**Wiring status (2026-12-19):** set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_ADMIN_CHAT_ID` in `.env`. `build_dependencies` then builds the bot on the control plane's own API (a client that waits longer than the question budget), with question workers, and adds it as a notification channel from "info"; `python -m gpuops.main` runs its loop on a background thread.

## Testing

| Suite | What it checks |
| --- | --- |
| `tests/modules/test_telegram_transport.py` | The `ChatTransport` contract, run against `TelegramBotApi` (with an in-process fake Telegram server) and `ChatUser`. Also the Bot API's own promises: inline keyboards, splitting, stale presses, failures, 429. |
| `tests/modules/test_telegram_bot.py` | The bot against `ChatUser` and `FakeControlPlaneApi` (`tests/fakes.py`). Tests press buttons by their label. |
| `tests/modules/test_notify.py` | `TelegramBot` is one of the params of the `Notifier` contract suite. |
| `tests/e2e/test_telegram.py` | The bot from `build_bot`, against the whole system's API. |

```
uv run pytest tests/modules/test_telegram_transport.py tests/modules/test_telegram_bot.py
uv run --env-file .env pytest -m integration tests/modules/test_telegram_transport.py
```
The integration test sends one real message with a button, and skips when the two variables aren't set.

## Known limits

- **Replay after a restart:** the `getUpdates` offset lives only in memory. After a restart, Telegram resends the updates that were never confirmed (it keeps them up to 24 hours), so the last batch can replay. A question is then asked twice. A press is harmless, because it gets 409, "already decided".
- **Message length:** the 4,096 limit is counted in Python characters, while Telegram counts UTF-16 units. A text dense in emoji could go slightly over.
- **No batching:** each notification is its own message. Grouping a tick's alerts, and an outbox for approval requests that failed to send, belong to the notify and actions modules.
- **Plain text only:** no Markdown or HTML formatting, and no typing indicator while a question runs.
- **Sync and thread-based:** there's no asyncio. `poll()` blocks for up to `poll_timeout_s`, so it must run on its own thread, not on the control-plane tick.
