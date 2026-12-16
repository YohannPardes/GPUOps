"""ntfy (https://ntfy.sh): short push alerts to the administrator's phone."""

import httpx

from gpuops.domain.notifications import Notification
from gpuops.notify.base import Notifier


class NtfyNotifier(Notifier):
    """Publishes to one topic. Higher severity, higher ntfy priority."""

    def __init__(self, topic_url: str, token: str | None = None, client: httpx.Client | None = None) -> None:
        self._topic_url = topic_url
        self._token = token
        self._client = client or httpx.Client(timeout=10)

    def notify(self, notification: Notification) -> None:
        raise NotImplementedError
