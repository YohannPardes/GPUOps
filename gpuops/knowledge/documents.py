"""A converted document: the structured elements a converter reads out of a file, before chunking."""

from dataclasses import dataclass
from typing import Literal

from gpuops.domain.knowledge import DocMetadata

ElementKind = Literal["heading", "paragraph", "table", "code", "caption"]

TableRows = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Element:
    kind: ElementKind
    text: str
    page: int | None = None
    level: int | None = None  # headings only: 0 = document title, 1 = top section, ...
    rows: TableRows | None = None  # tables only: header row first
    language: str | None = None  # code only: fence language, e.g. "bash" (None when unknown)


@dataclass(frozen=True)
class Document:
    metadata: DocMetadata
    elements: tuple[Element, ...]


def numbering_level(text: str) -> int | None:
    """Heading level from its section number: "4. Diagnosis" -> 1, "4.1 Find what..." -> 2; None without one."""
    raise NotImplementedError


def render_table(rows: TableRows, caption: str = "") -> str:
    """The table as GitHub-flavoured markdown, pipes inside cells escaped as "\\|"; the caption above it."""
    raise NotImplementedError
