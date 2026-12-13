"""The RAG module's entry point: ingest documents, then get the chunks relevant to a query."""

from gpuops.domain.knowledge import DocMetadata, Hit
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.base import DocumentConverter
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.vector_store import VectorStore


class KnowledgeBase:
    def __init__(
        self, converter: DocumentConverter, chunker: Chunker, embedder: Embedder, store: VectorStore, top_k: int
    ) -> None:
        self.converter = converter
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.top_k = top_k  # used when a search gives no k

    def ingest(self, data: bytes, media_type: str, metadata: DocMetadata) -> int:
        """Convert, chunk, embed and store a document, replacing any earlier version with the same doc_id.
        Returns the number of chunks stored. Raises UnsupportedMediaType or ConversionError for a bad file."""
        raise NotImplementedError

    def delete(self, doc_id: str) -> None:
        """Forget a document."""
        raise NotImplementedError

    def search(self, query: str, k: int | None = None, filters: dict[str, str] | None = None) -> list[Hit]:
        """The chunks most relevant to the query, best first. filters match DocMetadata fields exactly."""
        raise NotImplementedError
