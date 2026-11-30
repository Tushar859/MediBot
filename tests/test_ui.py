"""Tests for small display helpers in ui.py."""

from ui import escape_markdown


def test_escape_markdown_keeps_pdf_symbols_as_plain_text():
    text = "Phrase What It Means* - Small serving sizes cost $5 [see box 11]"

    escaped = escape_markdown(text)

    assert escaped == r"Phrase What It Means\* \- Small serving sizes cost \$5 \[see box 11\]"


def test_escape_markdown_leaves_ordinary_text_unchanged():
    assert escape_markdown("Eat 1,500 mg of sodium per day.") == "Eat 1,500 mg of sodium per day."
