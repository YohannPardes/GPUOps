from abc import ABC, abstractmethod

from gpuops.domain.knowledge import Chunk, Hit


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Insert or replace chunks by id; vectors[i] belongs to chunks[i]."""

    @abstractmethod
    def search(self, vector: list[float], k: int, filters: dict[str, str] | None = None) -> list[Hit]:
        """The k nearest chunks, best first. filters match DocMetadata fields exactly."""

    @abstractmethod
    def delete(self, doc_id: str) -> None:
        """Remove every chunk of a document."""


class InMemoryVectorStore(VectorStore):
    """Cosine search over a dict. For tests and small corpora."""

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        raise NotImplementedError

    def search(self, vector: list[float], k: int, filters: dict[str, str] | None = None) -> list[Hit]:
        raise NotImplementedError

    def delete(self, doc_id: str) -> None:
        raise NotImplementedError
