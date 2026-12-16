import math
from abc import ABC, abstractmethod
from collections.abc import Collection

from gpuops.domain.knowledge import Chunk, Hit


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Insert or replace chunks by id; vectors[i] belongs to chunks[i]."""

    @abstractmethod
    def search(self, vector: list[float], k: int, filters: dict[str, str] | None = None) -> list[Hit]:
        """The k nearest chunks, best first. filters match DocMetadata fields exactly.
        Raises ValueError when k < 1 or a filter names a field DocMetadata does not have."""

    @abstractmethod
    def delete(self, doc_id: str, keep: Collection[str] = ()) -> None:
        """Remove every chunk of a document, except the chunk ids in keep."""


class InMemoryVectorStore(VectorStore):
    """Cosine search over a dict. For tests and small corpora."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"got {len(chunks)} chunks but {len(vectors)} vectors")
        for chunk, vector in zip(chunks, vectors, strict=True):
            self._items[chunk.id] = (chunk, vector)

    def search(self, vector: list[float], k: int, filters: dict[str, str] | None = None) -> list[Hit]:
        hits = [
            Hit(chunk=chunk, score=_cosine(vector, stored))
            for chunk, stored in self._items.values()
            if all(getattr(chunk.metadata, field) == value for field, value in (filters or {}).items())
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]

    def delete(self, doc_id: str, keep: Collection[str] = ()) -> None:
        if keep:
            raise NotImplementedError
        self._items = {cid: item for cid, item in self._items.items() if item[0].metadata.doc_id != doc_id}


def _cosine(a: list[float], b: list[float]) -> float:
    norms = math.hypot(*a) * math.hypot(*b)
    return math.sumprod(a, b) / norms if norms else 0.0
