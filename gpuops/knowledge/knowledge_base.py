"""The RAG module's entry point: ingest documents, then get the chunks relevant to a query."""

from gpuops.domain.knowledge import DocMetadata, Hit
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.base import DocumentConverter
from gpuops.knowledge.documents import Document
from gpuops.knowledge.embedder import Embedder
from gpuops.knowledge.vector_store import VectorStore


class KnowledgeBase:
    """Ties the pipeline together: converter, chunker, embedder and vector store, each swappable."""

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
        elements = self.converter.convert(data, media_type)  # a bad file raises here, before the store is touched
        chunks = self.chunker.chunk_elements(Document(metadata, tuple(elements)))
        vectors = self.embedder.embed([chunk.text for chunk in chunks]) if chunks else []
        # write the new version first, then drop the old chunks it does not reuse:
        # if the write fails, the previous version is still there
        if chunks:
            self.store.upsert(chunks, vectors)
        self.store.delete(metadata.doc_id, keep={chunk.id for chunk in chunks})
        return len(chunks)

    def delete(self, doc_id: str) -> None:
        """Forget a document."""
        self.store.delete(doc_id)

    def search(self, query: str, k: int | None = None, filters: dict[str, str] | None = None) -> list[Hit]:
        """The chunks most relevant to the query, best first. filters match DocMetadata fields exactly."""
        [vector] = self.embedder.embed([query])
        return self.store.search(vector, self.top_k if k is None else k, filters)
