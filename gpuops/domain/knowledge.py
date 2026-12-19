"""RAG: documents cut into chunks with metadata, and search hits."""

from typing import Literal

from pydantic import BaseModel

# "lesson": a note the agent wrote about one of its own mistakes, kept apart from the factual kinds
DocKind = Literal["documentation", "runbook", "policy", "profile", "incident", "lesson"]


class DocMetadata(BaseModel):
    doc_id: str
    kind: DocKind
    source: str  # e.g. "pytorch", "nvidia-cuda", "internal"
    title: str
    version: str | None = None
    url: str | None = None  # where the document comes from, so an answer can cite it
    framework: str | None = None
    error_category: str | None = None


class Chunk(BaseModel):
    id: str
    text: str  # starts with its heading path, so it reads (and embeds) on its own
    metadata: DocMetadata
    heading_path: tuple[str, ...] = ()  # ("RB-101: Disk full", "4. Diagnosis", "4.1 Find what uses space")
    page: int | None = None  # page of the chunk's first element, when the format has pages


class Hit(BaseModel):
    chunk: Chunk
    score: float
