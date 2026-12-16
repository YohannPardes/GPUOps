"""Sends each notification to the channels that want it."""

from typing import get_args

from gpuops.domain.monitoring import Severity
from gpuops.domain.notifications import Notification
from gpuops.notify.base import NotificationFailed, Notifier

SEVERITIES: tuple[Severity, ...] = get_args(Severity)  # lowest first


class NotificationRouter(Notifier):
    """A notifier made of channels, each with the lowest severity it takes: e.g. Telegram from "info",
    ntfy from "critical"."""

    def __init__(self, channels: list[tuple[Notifier, Severity]]) -> None:
        self._channels = channels

    def notify(self, notification: Notification) -> None:
        """Tries every channel; if any failed, raises the first failure once the others have had their turn."""
        rank = SEVERITIES.index(notification.severity)
        failures = []
        for channel, lowest in self._channels:
            if rank >= SEVERITIES.index(lowest):
                try:
                    channel.notify(notification)
                except NotificationFailed as e:
                    failures.append(e)
        if failures:
            raise failures[0]
