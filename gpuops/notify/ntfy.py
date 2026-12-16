"""ntfy (https://ntfy.sh): short push alerts to the administrator's phone."""

import base64

import httpx

from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed, Notifier

PRIORITY = {"info": "3", "warning": "4", "critical": "5"}  # ntfy: 3 default, 5 max


class NtfyNotifier(Notifier):
    """Publishes to one topic. Higher severity, higher ntfy priority."""

    def __init__(self, topic_url: str, token: str | None = None, client: httpx.Client | None = None) -> None:
        """topic_url, e.g. https://ntfy.sh/<topic>; token for a protected topic; client to override the default
        one (10 s timeout)."""
        self._topic_url = topic_url
        self._token = token
        self._client = client or httpx.Client(timeout=10)

    def notify(self, notification: Notification) -> None:
        headers = {"Title": header(notification.title), "Priority": PRIORITY[notification.severity]}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            self._client.post(self._topic_url, content=notification.text, headers=headers).raise_for_status()
        except httpx.HTTPError as e:
            raise NotificationFailed(str(e)) from e


def header(text: str) -> str:
    """HTTP headers are ASCII: anything else goes RFC 2047 encoded, which ntfy decodes (e.g. "85°C")."""
    if text.isascii():
        return text
    return f"=?UTF-8?B?{base64.b64encode(text.encode()).decode()}?="
