import pytest

from gpuops.knowledge.documents import numbering_level, render_table


@pytest.mark.parametrize(
    ("text", "level"),
    [
        ("4. Diagnosis", 1),
        ("4 Diagnosis", 1),
        ("4.1 Find what uses space", 2),
        ("4.1.2. Check", 3),
        ("Diagnosis", None),
    ],
)
def test_numbering_level_counts_the_section_numbers(text: str, level: int | None) -> None:
    assert numbering_level(text) == level


def test_a_number_without_a_title_is_not_a_section() -> None:
    assert numbering_level("2026") is None


def test_render_table_is_markdown_with_pipes_escaped() -> None:
    rows = (("Step", "Command"), ("Find", "du -sh * | sort -h"))

    assert render_table(rows) == "| Step | Command |\n| --- | --- |\n| Find | du -sh * \\| sort -h |"


def test_render_table_puts_the_caption_above() -> None:
    assert render_table((("A",),), caption="Table 1").startswith("Table 1\n\n| A |")


def test_render_table_without_rows_is_the_caption() -> None:
    assert render_table((), caption="Table 1") == "Table 1"
