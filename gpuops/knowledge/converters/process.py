"""Runs a heavy converter (Docling) in a worker process, off the API threads and the tick."""

from collections.abc import Callable

from gpuops.knowledge.converters.base import DocumentConverter
from gpuops.knowledge.documents import Element


class ProcessConverter(DocumentConverter):
    """Converts in one worker process, built once from factory there (Docling loads its models once).
    A PDF can take tens of seconds of CPU and gigabytes of RAM: in the worker, it neither holds the GIL of the
    control plane nor grows its memory. One worker, so two large PDFs never convert at the same time."""

    def __init__(self, factory: Callable[[], DocumentConverter]) -> None:
        raise NotImplementedError

    def convert(self, data: bytes, media_type: str) -> list[Element]:
        raise NotImplementedError
