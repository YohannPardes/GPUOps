from gpuops.knowledge.converters.base import DocumentConverter
from gpuops.knowledge.documents import Element


class TextConverter(DocumentConverter):
    """Plain text -> one element per blank-line-separated block, a heading or a paragraph. No Docling."""

    def convert(self, data: bytes, media_type: str) -> list[Element]:
        raise NotImplementedError
