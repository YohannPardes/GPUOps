import pytest

from gpuops.domain.knowledge import Chunk, DocMetadata, Hit
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.base import ConversionError, UnsupportedMediaType
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import HashEmbedder

LATENCY = b"The p99 latency alert fires above 800 ms.\n\nRestart the api pods one at a time."


class RecordingStore(InMemoryVectorStore):
    """The in-memory store, remembering what it was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []
        self.searches: list[tuple[int, dict[str, str] | None]] = []

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        self.calls.append("upsert")
        super().upsert(chunks, vectors)

    def delete(self, doc_id: str) -> None:
        self.calls.append(f"delete {doc_id}")
        super().delete(doc_id)

    def search(self, vector: list[float], k: int, filters: dict[str, str] | None = None) -> list[Hit]:
        self.searches.append((k, filters))
        return super().search(vector, k, filters)


@pytest.fixture
def store() -> RecordingStore:
    return RecordingStore()


@pytest.fixture
def kb(store: RecordingStore) -> KnowledgeBase:
    # 90 characters: each paragraph above is its own chunk, after its "<title>\n\n" prefix
    return KnowledgeBase(TextConverter(), Chunker(max_length=90), HashEmbedder(), store, top_k=3)


def meta(doc_id: str = "rb-415") -> DocMetadata:
    return DocMetadata(doc_id=doc_id, kind="runbook", source="internal", title=f"{doc_id}.txt")


def test_ingest_replaces_the_documents_old_chunks_then_stores_the_new_ones(
    kb: KnowledgeBase, store: RecordingStore
) -> None:
    assert kb.ingest(LATENCY, "text/plain", meta()) == 2
    assert store.calls == ["delete rb-415", "upsert"]


def test_a_document_with_no_text_only_deletes(kb: KnowledgeBase, store: RecordingStore) -> None:
    assert kb.ingest(b"  \n\n ", "text/plain", meta()) == 0
    assert store.calls == ["delete rb-415"]


def test_search_uses_top_k_unless_given_and_passes_filters(kb: KnowledgeBase, store: RecordingStore) -> None:
    kb.search("restart the pods")
    kb.search("restart the pods", k=7, filters={"kind": "runbook"})

    assert store.searches == [(3, None), (7, {"kind": "runbook"})]


def test_delete_forgets_the_document(kb: KnowledgeBase, store: RecordingStore) -> None:
    kb.delete("rb-415")
    assert store.calls == ["delete rb-415"]


@pytest.mark.parametrize(
    ("data", "media_type", "error"),
    [(b"%PDF-1.7", "application/pdf", UnsupportedMediaType), (b"\xff\xfe", "text/plain", ConversionError)],
)
def test_a_bad_file_raises_and_leaves_the_store_untouched(
    kb: KnowledgeBase, store: RecordingStore, data: bytes, media_type: str, error: type[Exception]
) -> None:
    with pytest.raises(error):
        kb.ingest(data, media_type, meta())
    assert store.calls == []
