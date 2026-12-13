"""The RAG module on its own, through its public interface only: ingest documents, search, get relevant chunks.
Run against every vector store, with the deterministic HashEmbedder standing in for the embedding model."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from gpuops.domain.knowledge import DocKind, DocMetadata
from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.base import ConversionError, UnsupportedMediaType
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.qdrant_store import QdrantVectorStore
from gpuops.knowledge.vector_store import InMemoryVectorStore, VectorStore
from tests.fakes import HashEmbedder

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"

DISK = b"""Disk full
=========

Free space on /var/log with logrotate and delete old archives.

Escalate to the storage team when the disk keeps filling."""

CERT = b"""Certificate expiry
==================

Renew the TLS certificate with cert-manager before it expires."""


@pytest.fixture(params=["memory", "qdrant"])
def kb(request: pytest.FixtureRequest) -> Iterator[KnowledgeBase]:
    store: VectorStore = InMemoryVectorStore()
    if request.param == "qdrant":
        client = QdrantClient(":memory:")
        store = QdrantVectorStore(client, collection="kb", dimension=HashEmbedder.size)
    yield KnowledgeBase(TextConverter(), Chunker(max_length=300), HashEmbedder(), store, top_k=5)


def meta(doc_id: str, kind: DocKind = "runbook") -> DocMetadata:
    return DocMetadata(doc_id=doc_id, kind=kind, source="internal", title=doc_id)


def texts(kb: KnowledgeBase, query: str) -> list[str]:
    return [hit.chunk.text for hit in kb.search(query)]


def test_a_query_returns_the_relevant_chunk_first(kb: KnowledgeBase) -> None:
    kb.ingest(DISK, "text/plain", meta("disk"))
    kb.ingest(CERT, "text/plain", meta("cert"))

    [best, *_] = kb.search("renew the tls certificate")

    assert "Renew the TLS certificate" in best.chunk.text
    assert best.chunk.metadata == meta("cert")


def test_hits_are_ordered_best_first_and_capped_at_k(kb: KnowledgeBase) -> None:
    kb.ingest(DISK, "text/plain", meta("disk"))
    kb.ingest(CERT, "text/plain", meta("cert"))

    hits = kb.search("free space on /var/log", k=2)

    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_a_chunk_reads_on_its_own_with_its_heading_path(kb: KnowledgeBase) -> None:
    kb.ingest(DISK, "text/plain", meta("disk"))

    [best, *_] = kb.search("escalate to the storage team")

    assert best.chunk.heading_path == ("Disk full",)
    assert best.chunk.text.startswith("Disk full\n\n")


def test_filters_restrict_the_search_to_matching_documents(kb: KnowledgeBase) -> None:
    kb.ingest(DISK, "text/plain", meta("disk", kind="runbook"))
    kb.ingest(CERT, "text/plain", meta("cert", kind="policy"))

    hits = kb.search("renew the tls certificate", filters={"kind": "runbook"})

    assert hits and {h.chunk.metadata.doc_id for h in hits} == {"disk"}


def test_reingesting_a_document_replaces_it(kb: KnowledgeBase) -> None:
    kb.ingest(DISK, "text/plain", meta("disk"))

    kb.ingest(b"Disk full\n=========\n\nExtend the volume.", "text/plain", meta("disk"))

    found = " ".join(texts(kb, "logrotate old archives storage team volume"))
    assert "Extend the volume." in found
    assert "logrotate" not in found


def test_a_deleted_document_is_never_returned(kb: KnowledgeBase) -> None:
    kb.ingest(DISK, "text/plain", meta("disk"))
    kb.ingest(CERT, "text/plain", meta("cert"))

    kb.delete("cert")

    assert {h.chunk.metadata.doc_id for h in kb.search("renew the tls certificate")} == {"disk"}


def test_an_empty_knowledge_base_finds_nothing(kb: KnowledgeBase) -> None:
    assert kb.search("anything") == []


def test_ingest_says_how_many_chunks_it_stored(kb: KnowledgeBase) -> None:
    assert kb.ingest(DISK, "text/plain", meta("disk")) == len(kb.search("disk", k=100)) > 0


def test_search_returns_at_most_top_k_by_default(kb: KnowledgeBase) -> None:
    for i in range(6):
        kb.ingest(DISK, "text/plain", meta(f"disk-{i}"))  # 6 documents, more than top_k

    assert len(kb.search("disk")) == 5


def test_a_document_emptied_since_its_last_ingest_disappears(kb: KnowledgeBase) -> None:
    kb.ingest(DISK, "text/plain", meta("disk"))

    assert kb.ingest(b"  \n\n ", "text/plain", meta("disk")) == 0
    assert kb.search("disk") == []


@pytest.mark.parametrize(
    ("data", "media_type", "error"),
    [(b"%PDF-1.7", "application/pdf", UnsupportedMediaType), (b"\xff\xfe", "text/plain", ConversionError)],
    ids=["unsupported", "not-utf8"],
)
def test_a_bad_file_is_refused_and_the_previous_version_kept(
    kb: KnowledgeBase, data: bytes, media_type: str, error: type[Exception]
) -> None:
    kb.ingest(DISK, "text/plain", meta("disk"))

    with pytest.raises(error):
        kb.ingest(data, media_type, meta("disk"))

    assert {h.chunk.metadata.doc_id for h in kb.search("disk")} == {"disk"}


def test_a_real_runbook_is_found_by_its_section(kb: KnowledgeBase) -> None:
    kb.ingest((FIXTURES / "runbook_high_latency.txt").read_bytes(), "text/plain", meta("latency"))

    [best, *_] = kb.search("escalation on-call contact")

    assert best.chunk.metadata.doc_id == "latency"
    assert best.chunk.heading_path == ("RB-415: HIGH API LATENCY", "5. ESCALATION")
