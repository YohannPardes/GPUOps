"""RAG: documents cut into chunks with metadata, and search hits."""

from typing import Literal

from pydantic import BaseModel

DocKind = Literal["documentation", "runbook", "policy", "profile", "incident"]


class DocMetadata(BaseModel):
    doc_id: str
    kind: DocKind
    source: str  # e.g. "pytorch", "nvidia-cuda", "internal"
    title: str
    version: str | None = None
    framework: str | None = None
    error_category: str | None = None


class Chunk(BaseModel):
    id: str
    text: str
    metadata: DocMetadata


class Hit(BaseModel):
    chunk: Chunk
    score: float
