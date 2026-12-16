"""The bot: sends notifications to the administrator's chat and turns what they answer into API calls."""

from typing import Any, Protocol

from gpuops.domain.notifications import Notification
from gpuops.notify.base import Notifier
from gpuops.telegram.transport import ChatTransport


class ApiResponse(Protocol):
    status_code: int

    def json(self) -> Any: ...


class Api(Protocol):
    """An HTTP client for the control plane: httpx.Client in production, the FastAPI TestClient in tests."""

    def post(self, url: str, *, json: Any = None) -> ApiResponse: ...


class TelegramBot(Notifier):
    """Talks only to the administrator's chat; anything from another chat is ignored.

    - Reports: each notification becomes a message, with Approve / Reject buttons for its action_ids.
    - Approvals: a pressed button approves or rejects the action through the API, and the bot says how it went.
    - Chat: any text is asked to the agent through POST /api/questions, and the bot replies with its answer."""

    def __init__(self, transport: ChatTransport, api: Api, admin_chat_id: int) -> None:
        raise NotImplementedError

    def notify(self, notification: Notification) -> None:
        raise NotImplementedError

    def poll(self) -> None:
        """Handle everything the transport received since the last poll. Never raises on an API failure."""
        raise NotImplementedError
