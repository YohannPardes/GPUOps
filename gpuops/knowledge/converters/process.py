"""Runs a heavy converter (Docling) in a worker process, off the API threads and the tick."""

import multiprocessing
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor

from gpuops.knowledge.converters.base import DocumentConverter
from gpuops.knowledge.documents import Element

_worker: DocumentConverter | None = None  # the converter of this worker process


def _start(factory: Callable[[], DocumentConverter]) -> None:
    global _worker
    _worker = factory()


def _convert(data: bytes, media_type: str) -> list[Element]:
    assert _worker is not None, "the worker was not started"
    return _worker.convert(data, media_type)


class ProcessConverter(DocumentConverter):
    """Converts in one worker process, built once from factory there (Docling loads its models once).
    A PDF can take tens of seconds of CPU and gigabytes of RAM: in the worker, it neither holds the GIL of the
    control plane nor grows its memory. One worker, so two large PDFs never convert at the same time.
    Errors (UnsupportedMediaType, ConversionError) come back as they were raised."""

    def __init__(self, factory: Callable[[], DocumentConverter]) -> None:
        # spawn, not fork: forking a process that runs threads (the API, the tick) can deadlock the child
        self._pool = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=_start, initargs=(factory,)
        )

    def convert(self, data: bytes, media_type: str) -> list[Element]:
        return self._pool.submit(_convert, data, media_type).result()
