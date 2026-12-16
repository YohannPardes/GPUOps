"""Channels that carry notifications to the administrator: Telegram for everything, ntfy for quick phone alerts."""

from abc import ABC, abstractmethod

from gpuops.domain.notifications import Notification


class NotificationFailed(Exception):
    """The channel refused or couldn't be reached."""


class Notifier(ABC):
    @abstractmethod
    def notify(self, notification: Notification) -> None:
        """Deliver it. A channel with buttons offers Approve / Reject for its action_ids; the answer comes back
        through the API. Raises NotificationFailed if it couldn't be delivered."""
