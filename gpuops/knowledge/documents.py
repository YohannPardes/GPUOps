"""A converted document: the structured elements a converter reads out of a file, before chunking."""

import re
from dataclasses import dataclass
from typing import Literal

from gpuops.domain.knowledge import DocMetadata

ElementKind = Literal["heading", "paragraph", "table", "code", "caption"]

TableRows = tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Element:
    """One block of a document, as a converter read it."""

    kind: ElementKind
    text: str
    page: int | None = None
    level: int | None = None  # headings only: 0 = document title, 1 = top section, ...
    rows: TableRows | None = None  # tables only: header row first
    language: str | None = None  # code only: fence language, e.g. "bash" (None when unknown)


@dataclass(frozen=True)
class Document:
    """A file's elements in reading order, with the metadata every chunk of it carries."""

    metadata: DocMetadata
    elements: tuple[Element, ...]


# A section number at the start of a heading ("4." or "4.1"), then its title.
_SECTION_NUMBER = re.compile(r"(\d+(?:\.\d+)*)\.?\s+\S")


def numbering_level(text: str) -> int | None:
    """Heading level from its section number: "4. Diagnosis" -> 1, "4.1 Find what..." -> 2; None without one."""
    match = _SECTION_NUMBER.match(text)
    return match.group(1).count(".") + 1 if match else None


def render_table(rows: TableRows, caption: str = "") -> str:
    """The table as GitHub-flavoured markdown, pipes inside cells escaped as "\\|"; the caption above it.
    Escaping keeps the table structure while commands like "du | sort" stay readable."""
    if not rows:
        return caption

    def line(cells: tuple[str, ...]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    header, *body = rows
    table = "\n".join([line(header), "| " + " | ".join("---" for _ in header) + " |", *(line(r) for r in body)])
    return f"{caption}\n\n{table}" if caption else table
