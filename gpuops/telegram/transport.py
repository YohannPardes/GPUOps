"""The chat transport: how the bot sends and receives messages. TelegramBotApi is the real one."""

from abc import ABC, abstractmethod

from pydantic import BaseModel


class TransportFailed(Exception):
    """The chat service refused the call or couldn't be reached."""


class Button(BaseModel):
    """A button under a message. Telegram caps `data` at 64 bytes."""

    label: str
    data: str  # what comes back when it is pressed


class Incoming(BaseModel):
    """A message the user typed (text) or a button they pressed (data)."""

    chat_id: int
    text: str | None = None
    data: str | None = None


class ChatTransport(ABC):
    """A chat service the bot talks through. Implementations: TelegramBotApi, and ChatUser in tests/fakes.py."""

    @abstractmethod
    def send(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> None:
        """Send a message of any length, with rows of buttons under it. Raises TransportFailed."""

    @abstractmethod
    def receive(self) -> list[Incoming]:
        """What arrived since the last call, oldest first, each item once. May wait a little for news.
        Raises TransportFailed, and then loses nothing: what wasn't returned comes on a later call."""
