"""The chat transport: how the bot sends and receives messages. TelegramBotApi is the real one."""

from abc import ABC, abstractmethod

from pydantic import BaseModel


class Button(BaseModel):
    label: str
    data: str  # what comes back when it is pressed


class Incoming(BaseModel):
    """A message the user typed (text) or a button they pressed (data)."""

    chat_id: int
    text: str | None = None
    data: str | None = None


class ChatTransport(ABC):
    @abstractmethod
    def send(self, chat_id: int, text: str, buttons: list[list[Button]] | None = None) -> None:
        """Send a message, with rows of buttons under it."""

    @abstractmethod
    def receive(self) -> list[Incoming]:
        """What arrived since the last call, oldest first, each item once. May wait a little for news."""
