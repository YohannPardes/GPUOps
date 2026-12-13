"""PDF, DOCX, Markdown and HTML through Docling. Needs the optional docling group: uv sync --group docling."""

from gpuops.knowledge.converters.base import DocumentConverter
from gpuops.knowledge.documents import Element


class DoclingConverter(DocumentConverter):
    """Headings with their levels, paragraphs, tables with their rows, code with its language, captions, pages.
    Plain text goes to TextConverter."""

    def __init__(self) -> None:
        raise NotImplementedError

    def convert(self, data: bytes, media_type: str) -> list[Element]:
        raise NotImplementedError
