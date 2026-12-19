"""The bot: sends notifications to the administrator's chat and turns what they answer into API calls."""

import logging
from collections.abc import Callable
from functools import partial
from threading import Event
from typing import Any, Protocol

from gpuops.decisions.base import DecisionModel, DecisionUnavailable
from gpuops.domain.decisions import Choice
from gpuops.domain.incidents import Answer
from gpuops.domain.monitoring import MonitoringRule
from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed, Notifier
from gpuops.telegram.transport import Button, ChatTransport, TransportFailed

log = logging.getLogger(__name__)

ICONS = {"info": "ℹ️", "warning": "⚠️", "critical": "🚨"}
VERBS = {"approve": "approved", "reject": "rejected"}  # a button's data is "<verb>:<action id>"
RULE_COMMAND = "/rule"
INTENTS = {
    "question": "a question about the fleet, its jobs or its incidents, to answer",
    "rule": "a request to watch for something and alert or investigate when it happens (a monitoring rule)",
}


class ApiResponse(Protocol):
    """The part of an HTTP response the bot reads."""

    status_code: int

    def json(self) -> Any: ...


class Api(Protocol):
    """An HTTP client for the control plane: httpx.Client in production, the FastAPI TestClient in tests."""

    def post(self, url: str, *, json: Any = None) -> ApiResponse: ...


class TelegramBot(Notifier):
    """Talks only to the administrator's chat; anything from another chat is ignored. Keep that chat private:
    in a group, every member could approve.

    - Reports: each notification becomes a message, with Approve / Reject buttons for its action_ids.
    - Approvals: a pressed button approves or rejects the action through the API, and the bot says how it went.
    - Chat: text is asked to the agent through POST /api/questions, and the bot replies with its answer. With a
      router (route_with), text that asks to watch for something becomes a rule (POST /api/rules/from-text)."""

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
        self._router: DecisionModel | None = None
        self._min_confidence = 1.0

    def route_with(self, router: DecisionModel, min_confidence: float) -> None:
        """Route text with `router` (the "routing" chain): a rule only when it is at least `min_confidence` sure,
        or the text starts with /rule; a question otherwise."""
        self._router, self._min_confidence = router, min_confidence

    def notify(self, notification: Notification) -> None:
        """Send it to the admin chat. Raises NotificationFailed if the chat service refused it or was down."""
        lines = [f"{ICONS[notification.severity]} {notification.title}", notification.text]
        if notification.node_id:
            lines.append(f"Node: {notification.node_id}")
        buttons = [
            [Button(label="Approve", data=f"approve:{a}"), Button(label="Reject", data=f"reject:{a}")]
            for a in notification.action_ids
        ]
        try:
            self._transport.send(self._admin, "\n".join(lines), buttons)
        except TransportFailed as e:
            raise NotificationFailed(str(e)) from e

    def run(self, stop: Event, retry_s: float = 5.0) -> None:
        """Poll until `stop` is set. While the chat service is unreachable, retry every `retry_s` seconds."""
        while not stop.is_set():
            try:
                self.poll()
            except TransportFailed as e:
                log.warning("Telegram unreachable, retrying in %ss: %s", retry_s, e)
                stop.wait(retry_s)

    def poll(self) -> None:
        """Handle everything the transport received since the last poll. Raises TransportFailed only when nothing
        could be received; a failed API call or reply is logged and the other items are still handled."""
        for incoming in self._transport.receive():
            if incoming.chat_id != self._admin:
                continue
            if incoming.data:
                self._reply(partial(self._decide, incoming.data))
            elif incoming.text:
                self._background(partial(self._reply, partial(self._chat, incoming.text)))

    def _reply(self, handle: Callable[[], str]) -> None:
        try:
            reply = handle()
        except Exception:  # the control plane is down or broken: tell the user, keep the bot alive
            log.exception("handling a Telegram message failed")
            reply = "Sorry, GPUOps could not handle that. Try again in a moment."
        try:
            self._transport.send(self._admin, reply)
        except TransportFailed as e:
            log.warning("could not reply on Telegram: %s", e)

    def _decide(self, data: str) -> str:
        verb, _, action_id = data.partition(":")
        if verb not in VERBS:
            return "That button is out of date."
        response = self._api.post(f"/api/actions/{action_id}/{verb}")
        if response.status_code == 200:
            return f"Action {action_id} {VERBS[verb]}."
        if response.status_code == 409:
            return f"Action {action_id} was already decided."
        if response.status_code == 404:
            return f"Action {action_id} no longer exists."
        raise RuntimeError(f"the API answered {response.status_code}")

    def _chat(self, text: str) -> str:
        if text.startswith(RULE_COMMAND):
            return self._create_rule(text.removeprefix(RULE_COMMAND).strip())
        return self._create_rule(text) if self._intent(text) == "rule" else self._ask(text)

    def _intent(self, text: str) -> str:
        """The router's sure answer; "question" when there is none. Hard logic: a text ending in ? is a question."""
        if self._router is None:
            return "question"
        intent = Choice(instructions="What does the administrator want?", options=INTENTS)
        if text.rstrip().endswith("?"):
            intent.default = "question"
        try:
            decision = self._router.decide({"message": text}, {"intent": intent})["intent"]
        except DecisionUnavailable:
            return "question"
        return str(decision.value) if decision.confidence >= self._min_confidence else "question"

    def _create_rule(self, text: str) -> str:
        response = self._api.post("/api/rules/from-text", json={"text": text})
        if response.status_code == 422:
            return "I could not turn that into a rule. Say what to watch, when, and whether to alert or investigate."
        if response.status_code != 201:
            raise RuntimeError(f"the API answered {response.status_code}")
        rule = MonitoringRule.model_validate(response.json())
        return f"Rule created: {rule.name} ({rule.id})."

    def _ask(self, question: str) -> str:
        response = self._api.post("/api/questions", json={"question": question})
        if response.status_code != 200:
            raise RuntimeError(f"the API answered {response.status_code}")
        answer = Answer.model_validate(response.json())
        if answer.related_incident_id:
            return f"{answer.answer}\n\nIncident filed: {answer.related_incident_id}"
        return answer.answer
