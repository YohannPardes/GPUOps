"""Contract tests: one suite written against VectorStore, run once per implementation.
Qdrant runs in-process (":memory:"), so no server is needed. The same suite runs against a real
Qdrant server with -m integration (QDRANT_URL, default http://localhost:6333)."""

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from gpuops.domain.knowledge import Chunk, DocKind, DocMetadata
from gpuops.knowledge.qdrant_store import QdrantVectorStore
from gpuops.knowledge.vector_store import InMemoryVectorStore, VectorStore

DIM = 8


QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")


def server_client() -> QdrantClient:
    client = QdrantClient(url=QDRANT_URL, timeout=5)
    try:
        client.get_collections()
    except Exception:
        pytest.skip(f"no Qdrant server at {QDRANT_URL}")
    return client


@pytest.fixture(params=["memory", "qdrant", pytest.param("qdrant-server", marks=pytest.mark.integration)])
def store(request: pytest.FixtureRequest) -> Iterator[VectorStore]:
    if request.param == "memory":
        yield InMemoryVectorStore()
        return
    client = server_client() if request.param == "qdrant-server" else QdrantClient(":memory:")
    collection = f"test-{uuid.uuid4().hex}"  # a server keeps collections between tests
    yield QdrantVectorStore(client, collection=collection, dimension=DIM)
    client.delete_collection(collection)
    client.close()


def chunk(cid: str, doc_id: str = "a", kind: DocKind = "runbook", text: str = "text") -> Chunk:
    metadata = DocMetadata(doc_id=doc_id, kind=kind, source="internal", title=doc_id.upper())
    return Chunk(id=cid, text=text, metadata=metadata)


def vec(i: int) -> list[float]:
    """A unit vector along axis i: easy to reason about similarity."""
    v = [0.0] * DIM
    v[i] = 1.0
    return v


def ids(store: VectorStore, filters: dict[str, str] | None = None) -> set[str]:
    return {hit.chunk.id for hit in store.search(vec(0), k=100, filters=filters)}


def test_search_returns_the_nearest_chunk_first(store: VectorStore) -> None:
    store.upsert([chunk("a"), chunk("b")], [vec(1), vec(0)])

    hits = store.search(vec(0), k=2)

    assert [h.chunk.id for h in hits] == ["b", "a"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].score > hits[1].score


def test_search_returns_at_most_k(store: VectorStore) -> None:
    store.upsert([chunk("a"), chunk("b"), chunk("c")], [vec(0), vec(1), vec(2)])

    assert len(store.search(vec(0), k=2)) == 2
    assert len(store.search(vec(0), k=10)) == 3


def test_search_on_an_empty_store_returns_nothing(store: VectorStore) -> None:
    assert store.search(vec(0), k=5) == []


def test_upserting_the_same_id_replaces_it(store: VectorStore) -> None:
    store.upsert([chunk("a", text="old")], [vec(0)])
    store.upsert([chunk("a", text="new")], [vec(0)])

    [hit] = store.search(vec(0), k=10)
    assert hit.chunk.text == "new"


def test_delete_removes_only_that_document(store: VectorStore) -> None:
    store.upsert([chunk("a1", "a"), chunk("a2", "a"), chunk("b1", "b")], [vec(0), vec(1), vec(2)])

    store.delete("a")
    store.delete("unknown")

    assert ids(store) == {"b1"}


def test_delete_can_keep_some_chunks_of_the_document(store: VectorStore) -> None:
    # how a new version replaces the old one without a moment where the document is missing
    store.upsert([chunk("a1", "a"), chunk("a2", "a"), chunk("b1", "b")], [vec(0), vec(1), vec(2)])

    store.delete("a", keep={"a2"})

    assert ids(store) == {"a2", "b1"}


def test_a_filter_on_an_unknown_field_is_refused(store: VectorStore) -> None:
    store.upsert([chunk("a")], [vec(0)])

    with pytest.raises(ValueError, match="nope"):
        store.search(vec(0), k=1, filters={"nope": "x"})


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_refused(store: VectorStore, k: int) -> None:
    with pytest.raises(ValueError):
        store.search(vec(0), k=k)


def test_filters_match_metadata_fields_exactly(store: VectorStore) -> None:
    store.upsert(
        [chunk("r", kind="runbook"), chunk("p", kind="policy"), chunk("b", doc_id="b", kind="runbook")],
        [vec(0), vec(1), vec(2)],
    )

    assert ids(store, {"kind": "runbook"}) == {"r", "b"}
    assert ids(store, {"kind": "runbook", "doc_id": "a"}) == {"r"}
    assert ids(store, {"kind": "incident"}) == set()


def test_a_chunk_comes_back_exactly_as_stored(store: VectorStore) -> None:
    metadata = DocMetadata(doc_id="rb-101", kind="runbook", source="internal", title="Disk full", version="2")
    stored = Chunk(
        id="rb-101#1",
        text="Disk full > Fix\n\nRun `du -sh *`.",
        metadata=metadata,
        heading_path=("Disk full", "Fix"),
        page=3,
    )
    store.upsert([stored], [vec(0)])

    [hit] = store.search(vec(0), k=1)

    assert hit.chunk == stored


def test_a_mismatched_upsert_writes_nothing(store: VectorStore) -> None:
    with pytest.raises(ValueError):
        store.upsert([chunk("a"), chunk("b")], [vec(0)])

    assert ids(store) == set()


def test_qdrant_refuses_a_collection_of_another_dimension() -> None:
    # e.g. the embedding model changed but the collection was not recreated
    client = QdrantClient(":memory:")
    QdrantVectorStore(client, collection="kb", dimension=DIM)

    with pytest.raises(ValueError, match="dimension"):
        QdrantVectorStore(client, collection="kb", dimension=DIM * 2)


def test_qdrant_chunks_survive_a_restart(tmp_path: Path) -> None:
    # ingestion and search can be different processes: a reopened store sees what was written
    first = QdrantClient(path=str(tmp_path))
    QdrantVectorStore(first, collection="kb", dimension=DIM).upsert([chunk("a")], [vec(0)])
    first.close()

    reopened = QdrantClient(path=str(tmp_path))
    assert [h.chunk.id for h in QdrantVectorStore(reopened, collection="kb", dimension=DIM).search(vec(0), k=1)] == [
        "a"
    ]
    reopened.close()


@pytest.mark.integration
def test_qdrant_server_indexes_the_fields_it_filters_on() -> None:
    # without payload indexes, every filtered search and every delete scans the whole collection
    client = server_client()
    collection = f"test-{uuid.uuid4().hex}"
    QdrantVectorStore(client, collection=collection, dimension=DIM)

    indexed = client.get_collection(collection).payload_schema

    assert {"metadata.doc_id", "metadata.kind"} <= set(indexed)
    client.delete_collection(collection)
