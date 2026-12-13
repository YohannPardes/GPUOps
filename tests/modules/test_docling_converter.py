"""Opt-in (pytest -m integration) and skipped without the docling group (uv sync --group docling).
Slow: the first PDF downloads Docling's layout models from Hugging Face."""

from pathlib import Path

import pytest

from gpuops.knowledge.documents import Element

pytestmark = pytest.mark.integration
pytest.importorskip("docling")

from gpuops.knowledge.converters.docling import DoclingConverter  # noqa: E402  (needs the docling group)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "knowledge"
MD, PDF, TXT = "text/markdown", "application/pdf", "text/plain"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


@pytest.fixture(scope="module")
def converter() -> DoclingConverter:
    return DoclingConverter()


def convert(converter: DoclingConverter, filename: str, media_type: str) -> list[Element]:
    return converter.convert((FIXTURES / filename).read_bytes(), media_type)


def all_text(elements: list[Element]) -> str:
    return "\n".join(e.text for e in elements)


def table_rows(markdown: str) -> list[list[str]]:
    """Every markdown table row as a list of stripped cells (ignores column padding)."""
    lines = [line.strip() for line in markdown.splitlines() if line.strip().startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def test_an_empty_document_gives_no_elements(converter: DoclingConverter) -> None:
    assert converter.convert(b"", TXT) == []


@pytest.mark.parametrize(
    ("filename", "media_type", "expected_text"),
    [
        (
            "runbook_cert_expiry.md",
            MD,
            "Figure 1: cert-manager renews 21 days before expiry using an ACME DNS-01 challenge.",
        ),
        ("runbook_disk_full.pdf", PDF, "below 70% with df -h /var/log."),
        ("runbook_db_failover.docx", DOCX, "PostgreSQL Primary Failover"),
        ("runbook_high_latency.txt", TXT, "Alert ApiLatencyP99High fires: p99 latency above 800 ms for 5 minutes."),
    ],
)
def test_every_format_is_converted(
    converter: DoclingConverter, filename: str, media_type: str, expected_text: str
) -> None:
    assert expected_text in all_text(convert(converter, filename, media_type))


@pytest.mark.parametrize(
    ("filename", "media_type", "pages"),
    [
        ("runbook_cert_expiry.md", MD, {None}),
        ("runbook_disk_full.pdf", PDF, {1, 2, 3}),
        ("runbook_db_failover.docx", DOCX, {None}),
    ],
)
def test_only_pdfs_have_pages(
    converter: DoclingConverter, filename: str, media_type: str, pages: set[int | None]
) -> None:
    assert {e.page for e in convert(converter, filename, media_type)} == pages


@pytest.mark.parametrize(
    ("filename", "media_type", "header", "row"),
    [
        (
            "runbook_cert_expiry.md",
            MD,
            ["Level", "Who", "Contact"],
            ["L2", "Edge Networking on-call", "PagerDuty: edge-net"],
        ),
        (
            "runbook_disk_full.pdf",
            PDF,
            ["Mount", "Warning", "Critical", "Action"],
            ["/var/log", "85%", "95%", "Follow this runbook"],
        ),
        (
            "runbook_db_failover.docx",
            DOCX,
            ["Step", "Command", "Expected result"],
            ["Unmask service", "sudo systemctl unmask patroni", "Unit loaded"],
        ),
    ],
)
def test_tables_are_parsed(
    converter: DoclingConverter, filename: str, media_type: str, header: list[str], row: list[str]
) -> None:
    rows = table_rows(all_text(convert(converter, filename, media_type)))

    assert header in rows
    assert row in rows


@pytest.mark.parametrize(
    ("filename", "media_type", "command"),
    [
        ("runbook_db_failover.docx", DOCX, "sudo systemctl stop patroni && sudo systemctl mask patroni"),
        ("runbook_cert_expiry.md", MD, "--from-literal=token=<NEW_TOKEN>"),
    ],
)
def test_commands_are_not_html_escaped(
    converter: DoclingConverter, filename: str, media_type: str, command: str
) -> None:
    text = all_text(convert(converter, filename, media_type))

    assert command in text
    assert "&amp;" not in text and "&lt;" not in text


@pytest.mark.parametrize(
    ("filename", "media_type", "title", "section", "subsection"),
    [
        (
            "runbook_cert_expiry.md",
            MD,
            "RB-310: TLS Certificate Expiry",
            "3. Diagnosis",
            "3.1 Check the certificate status",
        ),
        (
            "runbook_db_failover.docx",
            DOCX,
            "RB-204: PostgreSQL Primary Failover",
            "4. Failover procedure",
            "4.1 Promote the replica",
        ),
        (
            "runbook_disk_full.pdf",
            PDF,
            "RB-101: Disk Space Exhaustion on Log Servers",
            "4. Diagnosis",
            "4.1 Find what is using the space",
        ),
    ],
)
def test_heading_levels_nest_like_the_numbering(
    converter: DoclingConverter, filename: str, media_type: str, title: str, section: str, subsection: str
) -> None:
    # flat levels make every heading replace the previous one: "4.1 ..." would lose its "4. ..." parent
    levels = {e.text: e.level or 0 for e in convert(converter, filename, media_type) if e.kind == "heading"}

    assert levels[title] < levels[section] < levels[subsection]


def test_pdf_code_block_keeps_one_command_per_line(converter: DoclingConverter) -> None:
    # joined, the two commands read as one that can't be run: "df -h /var/log sudo du -xh ..."
    codes = [e.text for e in convert(converter, "runbook_disk_full.pdf", PDF) if e.kind == "code"]

    assert "df -h /var/log\nsudo du -xh /var/log | sort -rh | head -20" in codes


def test_pdf_numbered_steps_are_separate_items(converter: DoclingConverter) -> None:
    step = next(e.text for e in convert(converter, "runbook_disk_full.pdf", PDF) if "Force a log rotation" in e.text)

    assert "Compress logs" not in step


def test_other_media_types_are_unsupported(converter: DoclingConverter) -> None:
    from gpuops.knowledge.converters.base import UnsupportedMediaType

    with pytest.raises(UnsupportedMediaType):
        converter.convert(b"x", "image/png")
