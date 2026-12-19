"""Loading a folder of documents into the knowledge base, through ingest_folder and KnowledgeBase.search only."""

from pathlib import Path

import pytest

from gpuops.knowledge.chunker import Chunker
from gpuops.knowledge.converters.text import TextConverter
from gpuops.knowledge.folder import ingest_folder
from gpuops.knowledge.knowledge_base import KnowledgeBase
from gpuops.knowledge.vector_store import InMemoryVectorStore
from tests.fakes import HashEmbedder

ROOT = Path(__file__).parents[2]


@pytest.fixture
def kb() -> KnowledgeBase:
    return KnowledgeBase(TextConverter(), Chunker(1500), HashEmbedder(), InMemoryVectorStore(), top_k=20)


def docs(kb: KnowledgeBase) -> dict[str, tuple[str, str]]:
    """Every stored doc id with its kind and title."""
    return {h.chunk.metadata.doc_id: (h.chunk.metadata.kind, h.chunk.metadata.title) for h in kb.search("x", k=100)}


def test_each_text_file_becomes_a_document_titled_by_its_first_line(kb: KnowledgeBase, tmp_path: Path) -> None:
    (tmp_path / "rb-disk.md").write_text("RB-1: Disk full\n\nFree space on /var/log.")
    (tmp_path / "policy-spend.txt").write_text("\nPOL-1: Cloud spend\n\nAny rental needs approval.")
    (tmp_path / "profile-team.md").write_text("Team profile\n\nThe ML team trains nightly.")

    results = ingest_folder(kb, tmp_path)

    assert [(r.doc_id, r.error) for r in results] == [("policy-spend", None), ("profile-team", None), ("rb-disk", None)]
    assert all(r.chunks > 0 for r in results)
    assert docs(kb) == {
        "rb-disk": ("runbook", "RB-1: Disk full"),
        "policy-spend": ("policy", "POL-1: Cloud spend"),
        "profile-team": ("profile", "Team profile"),
    }


def test_files_without_a_kind_prefix_get_the_default_kind(kb: KnowledgeBase, tmp_path: Path) -> None:
    (tmp_path / "manual.md").write_text("Cluster manual\n\nHow to use the cluster.")

    ingest_folder(kb, tmp_path, default_kind="documentation")

    assert docs(kb) == {"manual": ("documentation", "Cluster manual")}


def test_subfolders_are_read_and_their_path_is_part_of_the_doc_id(kb: KnowledgeBase, tmp_path: Path) -> None:
    (tmp_path / "gpu").mkdir()
    (tmp_path / "gpu" / "rb-oom.md").write_text("CUDA OOM\n\nLower the batch size.")

    [result] = ingest_folder(kb, tmp_path)

    assert result.doc_id == "gpu/rb-oom"
    assert "gpu/rb-oom" in docs(kb)


def test_ingesting_again_replaces_a_document_instead_of_duplicating_it(kb: KnowledgeBase, tmp_path: Path) -> None:
    doc = tmp_path / "rb-disk.md"
    doc.write_text("Disk full\n\nOld advice.")
    ingest_folder(kb, tmp_path)
    doc.write_text("Disk full\n\nNew advice.")
    ingest_folder(kb, tmp_path)

    texts = [h.chunk.text for h in kb.search("advice", k=100)]
    assert any("New advice." in t for t in texts)
    assert not any("Old advice." in t for t in texts)


def test_unknown_extensions_are_skipped(kb: KnowledgeBase, tmp_path: Path) -> None:
    (tmp_path / "logo.png").write_bytes(b"\x89PNG")
    (tmp_path / "rb-disk.md").write_text("Disk full\n\nFree space.")

    assert [r.doc_id for r in ingest_folder(kb, tmp_path)] == ["rb-disk"]


def test_a_file_the_converter_cannot_read_is_reported_and_the_others_still_go_in(
    kb: KnowledgeBase, tmp_path: Path
) -> None:
    (tmp_path / "a-handbook.pdf").write_bytes(b"%PDF-1.7")  # the text converter reads no PDF
    (tmp_path / "rb-disk.md").write_text("Disk full\n\nFree space.")

    failed, ok = ingest_folder(kb, tmp_path)

    assert failed.doc_id == "a-handbook" and failed.error and failed.chunks == 0
    assert ok.error is None
    assert set(docs(kb)) == {"rb-disk"}


def test_the_shipped_runbooks_all_go_in(kb: KnowledgeBase) -> None:
    results = ingest_folder(kb, ROOT / "docs" / "runbooks")

    assert results and all(r.error is None and r.chunks > 0 for r in results)


FRONT_MATTER = """---
title: "nvidia-smi: reading the output"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/nvidia-smi/index.html
license: "NVIDIA copyright; summarized"
retrieved: 2026-12-19
---

# nvidia-smi

Perf shows the P-state, from P0 (fastest) to P12.
"""


def test_front_matter_sets_the_title_kind_source_and_url(kb: KnowledgeBase, tmp_path: Path) -> None:
    (tmp_path / "nvidia-smi.md").write_text(FRONT_MATTER)

    [result] = ingest_folder(kb, tmp_path)

    assert result.error is None
    [hit] = kb.search("P-state", k=1)
    meta = hit.chunk.metadata
    assert (meta.kind, meta.source, meta.title) == ("documentation", "nvidia", "nvidia-smi: reading the output")
    assert meta.url == "https://docs.nvidia.com/deploy/nvidia-smi/index.html"


def test_front_matter_is_not_part_of_the_searchable_text(kb: KnowledgeBase, tmp_path: Path) -> None:
    (tmp_path / "nvidia-smi.md").write_text(FRONT_MATTER)

    ingest_folder(kb, tmp_path)

    texts = [h.chunk.text for h in kb.search("license retrieved", k=100)]
    assert texts and not any("retrieved:" in t or "license:" in t for t in texts)


def test_files_without_front_matter_have_no_url(kb: KnowledgeBase, tmp_path: Path) -> None:
    (tmp_path / "rb-disk.md").write_text("Disk full\n\nFree space.")

    ingest_folder(kb, tmp_path)

    [hit] = kb.search("disk", k=1)
    assert hit.chunk.metadata.url is None and hit.chunk.metadata.source == "internal"


def test_the_shipped_knowledge_documents_all_go_in_as_documentation_with_a_url(kb: KnowledgeBase) -> None:
    results = ingest_folder(kb, ROOT / "docs" / "knowledge")

    assert results and all(r.error is None and r.chunks > 0 for r in results)
    metas = {h.chunk.metadata.doc_id: h.chunk.metadata for h in kb.search("GPU", k=1000)}
    assert set(metas) == {r.doc_id for r in results}
    assert all(m.kind == "documentation" and m.url for m in metas.values())
