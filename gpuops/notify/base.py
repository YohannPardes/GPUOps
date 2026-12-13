"""Outgoing messages to the administrator. Telegram is the first implementation."""

from abc import ABC, abstractmethod

from gpuops.domain.actions import ActionProposal
from gpuops.domain.incidents import Anomaly, IncidentReport, Notification


class Notifier(ABC):
    @abstractmethod
    def send(self, text: str) -> None: ...

    @abstractmethod
    def alert(self, anomaly: Anomaly) -> None: ...

    @abstractmethod
    def report(self, report: IncidentReport) -> None: ...

    @abstractmethod
    def ask_approval(self, proposal: ActionProposal) -> None:
        """Show the proposal with Approve / Reject; the answer comes back through the API."""

    @abstractmethod
    def notify(self, notification: Notification) -> None:
        """A message the agent wrote for a case (already deduplicated and rate-limited by the backend)."""
