"""Contract tests: one suite written against DocumentConverter, run once per implementation.
Docling runs with -m integration and the docling group (uv sync --group docling)."""

from collections.abc import Iterator

import pytest

from gpuops.knowledge.converters.base import ConversionError, DocumentConverter, UnsupportedMediaType
from gpuops.knowledge.converters.process import ProcessConverter
from gpuops.knowledge.converters.text import TextConverter

RUNBOOK = b"Disk full\n=========\n\nFree space on /var/log.\n\nEscalate to the storage team."


def docling() -> DocumentConverter:
    pytest.importorskip("docling")
    from gpuops.knowledge.converters.docling import DoclingConverter

    return DoclingConverter()


@pytest.fixture(
    scope="module",
    params=["text", "text-in-a-process", pytest.param("docling", marks=pytest.mark.integration)],
)
def converter(request: pytest.FixtureRequest) -> Iterator[DocumentConverter]:
    if request.param == "text":
        yield TextConverter()
    elif request.param == "text-in-a-process":
        yield ProcessConverter(TextConverter)
    else:
        yield docling()


def test_plain_text_gives_its_blocks_in_reading_order(converter: DocumentConverter) -> None:
    elements = converter.convert(RUNBOOK, "text/plain")

    assert [e.text for e in elements] == ["Disk full", "Free space on /var/log.", "Escalate to the storage team."]
    assert elements[0].kind == "heading"


@pytest.mark.parametrize("data", [b"", b"\n\n  \n"], ids=["empty", "blank"])
def test_an_empty_file_gives_no_elements(converter: DocumentConverter, data: bytes) -> None:
    assert converter.convert(data, "text/plain") == []


def test_an_unknown_media_type_is_unsupported(converter: DocumentConverter) -> None:
    with pytest.raises(UnsupportedMediaType):
        converter.convert(b"GIF89a", "image/gif")


def test_bytes_that_are_not_utf8_text_are_a_conversion_error(converter: DocumentConverter) -> None:
    with pytest.raises(ConversionError):
        converter.convert(b"\xff\xfe\xfa", "text/plain")
