"""The bot: sends notifications to the administrator's chat and turns what they answer into API calls."""

from collections.abc import Callable
from threading import Event
from typing import Any, Protocol

from gpuops.domain.incidents import Answer
from gpuops.domain.notifications import Notification
from gpuops.notify.base import Notifier
from gpuops.telegram.transport import Button, ChatTransport, Incoming

ICONS = {"info": "ℹ️", "warning": "⚠️", "critical": "🚨"}
VERBS = {"approve": "approved", "reject": "rejected"}  # a button's data is "<verb>:<action id>"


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

    def __init__(
        self,
        transport: ChatTransport,
        api: Api,
        admin_chat_id: int,
        background: Callable[[Callable[[], None]], object] = lambda job: job(),
    ) -> None:
        """`background` runs a question's slow agent call, e.g. ThreadPoolExecutor(4).submit, so button presses
        are not held up behind it. The default runs it right away."""
        self._transport = transport
        self._api = api
        self._admin = admin_chat_id
        self._background = background

    def run(self, stop: Event, retry_s: float = 5.0) -> None:
        """Poll until `stop` is set. While the chat service is unreachable, retry every `retry_s` seconds."""
        raise NotImplementedError

    def notify(self, notification: Notification) -> None:
        lines = [f"{ICONS[notification.severity]} {notification.title}", notification.text]
        if notification.node_id:
            lines.append(f"Node: {notification.node_id}")
        buttons = [
            [Button(label="Approve", data=f"approve:{a}"), Button(label="Reject", data=f"reject:{a}")]
            for a in notification.action_ids
        ]
        self._transport.send(self._admin, "\n".join(lines), buttons)

    def poll(self) -> None:
        """Handle everything the transport received since the last poll. Never raises on an API failure."""
        for incoming in self._transport.receive():
            if incoming.chat_id != self._admin:
                continue
            try:
                reply = self._handle(incoming)
            except Exception:  # the control plane is down or broken: tell the user, keep the bot alive
                reply = "Sorry, GPUOps could not be reached. Try again in a moment."
            if reply:
                self._transport.send(self._admin, reply)

    def _handle(self, incoming: Incoming) -> str | None:
        if incoming.data:
            return self._decide(incoming.data)
        if incoming.text:
            return self._ask(incoming.text)
        return None

    def _decide(self, data: str) -> str | None:
        verb, _, action_id = data.partition(":")
        if verb not in VERBS:
            return None
        response = self._api.post(f"/api/actions/{action_id}/{verb}")
        if response.status_code == 200:
            return f"Action {action_id} {VERBS[verb]}."
        if response.status_code == 409:
            return f"Action {action_id} was already decided."
        if response.status_code == 404:
            return f"Action {action_id} no longer exists."
        raise RuntimeError(f"the API answered {response.status_code}")

    def _ask(self, question: str) -> str:
        response = self._api.post("/api/questions", json={"question": question})
        if response.status_code != 200:
            raise RuntimeError(f"the API answered {response.status_code}")
        answer = Answer.model_validate(response.json())
        if answer.related_incident_id:
            return f"{answer.answer}\n\nIncident filed: {answer.related_incident_id}"
        return answer.answer
