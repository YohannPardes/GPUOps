from collections.abc import Callable

from gpuops.domain.knowledge import Chunk
from gpuops.knowledge.documents import Document


class Chunker:
    """Cuts a document into chunks of at most max_length (measured by length_func), each under its heading path.
    Never cuts a sentence, a table row or a code line when it can avoid it."""

    def __init__(self, max_length: int, length_func: Callable[[str], int] = len) -> None:
        self.max_length = max_length
        self.length_func = length_func

    def chunk_elements(self, doc: Document) -> list[Chunk]:
        raise NotImplementedError
