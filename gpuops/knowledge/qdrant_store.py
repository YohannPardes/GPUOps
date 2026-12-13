from qdrant_client import QdrantClient

from gpuops.domain.knowledge import Chunk, Hit
from gpuops.knowledge.vector_store import VectorStore


class QdrantVectorStore(VectorStore):
    """Chunks in one Qdrant collection, cosine distance. The collection is created on first use."""

    def __init__(self, client: QdrantClient, collection: str, dimension: int) -> None:
        raise NotImplementedError

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        raise NotImplementedError

    def search(self, vector: list[float], k: int, filters: dict[str, str] | None = None) -> list[Hit]:
        raise NotImplementedError

    def delete(self, doc_id: str) -> None:
        raise NotImplementedError
