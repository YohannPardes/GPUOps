"""Sends each notification to the channels that want it."""

from typing import get_args

from gpuops.domain.monitoring import Severity
from gpuops.domain.notifications import Notification
from gpuops.notify.base import Notifier

SEVERITIES: tuple[Severity, ...] = get_args(Severity)  # lowest first


class NotificationRouter(Notifier):
    """A notifier made of channels, each with the lowest severity it takes: e.g. Telegram from "info",
    ntfy from "critical"."""

    def __init__(self, channels: list[tuple[Notifier, Severity]]) -> None:
        self._channels = channels

    def notify(self, notification: Notification) -> None:
        rank = SEVERITIES.index(notification.severity)
        for channel, lowest in self._channels:
            if rank >= SEVERITIES.index(lowest):
                channel.notify(notification)
