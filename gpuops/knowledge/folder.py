"""Loading a folder of business documents (runbooks, policies, manuals) into the knowledge base."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from gpuops.domain.knowledge import DocKind, DocMetadata
from gpuops.knowledge.converters.base import ConversionError, UnsupportedMediaType
from gpuops.knowledge.knowledge_base import KnowledgeBase

# Media types by file extension. Markdown is read as plain text, so it needs no Docling; PDF and DOCX do.
MEDIA_TYPES = {
    ".md": "text/plain",
    ".txt": "text/plain",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


@dataclass(frozen=True)
class FileResult:
    """What became of one file: its chunk count, or why it was not ingested."""

    path: Path
    doc_id: str
    chunks: int = 0
    error: str | None = None  # None when ingested


def ingest_folder(knowledge: KnowledgeBase, folder: Path, default_kind: DocKind = "runbook") -> list[FileResult]:
    """Ingests every file under `folder` with a known extension, in path order, and skips the rest.
    A file's doc id is its path under the folder without the extension, so ingesting it again replaces it.
    Its kind comes from its name (policy-*, profile-*), else default_kind. Its title is the first line of a text
    file, else the file name. A text file may start with YAML front matter (between --- lines) whose title, kind,
    source, version and url win over those; the front matter itself is not ingested.
    A file that can't be converted is reported in its result, and the others go on."""
    results = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in MEDIA_TYPES):
        doc_id = path.relative_to(folder).with_suffix("").as_posix()
        media_type = MEDIA_TYPES[path.suffix.lower()]
        data = path.read_bytes()
        front: dict[str, Any] = {}
        if media_type == "text/plain":
            front, data = _front_matter(data)
        fields = {"kind": _kind(path.stem, default_kind), "source": "internal", "title": _title(path, data, media_type)}
        fields |= {k: str(front[k]) for k in ("title", "kind", "source", "version", "url") if front.get(k)}
        meta = DocMetadata(doc_id=doc_id, **fields)
        try:
            results.append(FileResult(path, doc_id, knowledge.ingest(data, media_type, meta)))
        except (UnsupportedMediaType, ConversionError) as exc:
            results.append(FileResult(path, doc_id, error=f"{type(exc).__name__}: {exc}"))
    return results


def _front_matter(data: bytes) -> tuple[dict[str, Any], bytes]:
    """The YAML front matter of a text file and the text after it; no front matter gives {} and the text as is."""
    match = re.match(rb"---\r?\n(.*?)\r?\n---\r?\n", data, re.DOTALL)
    if not match:
        return {}, data
    front = yaml.safe_load(match.group(1))
    return (front if isinstance(front, dict) else {}), data[match.end() :]


def _kind(stem: str, default: DocKind) -> DocKind:
    if stem.startswith("policy-"):
        return "policy"
    if stem.startswith("profile-"):
        return "profile"
    return default


def _title(path: Path, data: bytes, media_type: str) -> str:
    """The first non-empty line of a text file; the file name when there is none, or for a binary format."""
    if media_type == "text/plain":
        lines = data.decode("utf-8", errors="replace").splitlines()
        if first := next((line.strip() for line in lines if line.strip()), None):
            return first
    return path.stem
