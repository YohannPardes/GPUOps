"""The converter port: a file's bytes in, its structured elements out, and the errors it may raise."""

from abc import ABC, abstractmethod

from gpuops.knowledge.documents import Element


class UnsupportedMediaType(Exception):
    """The converter cannot handle this format."""


class ConversionError(Exception):
    """The input has a supported format but could not be converted."""


class DocumentConverter(ABC):
    """Reads a file into elements. Implementations: TextConverter, DoclingConverter, ProcessConverter."""

    @abstractmethod
    def convert(self, data: bytes, media_type: str) -> list[Element]:
        """The file's elements in reading order, empty ones dropped. media_type picks the conversion,
        e.g. "text/plain", "application/pdf"."""
