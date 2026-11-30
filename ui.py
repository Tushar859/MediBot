"""Small display helpers for MediBot. Colours, fonts and corners come from .streamlit/config.toml."""

from __future__ import annotations

import re
from io import BytesIO
from typing import Any

import streamlit as st

EXAMPLE_QUESTIONS = [
    "Summarize the main points",
    "What symptoms are described?",
    "What treatments are mentioned?",
]

# Material icons are built into Streamlit: https://fonts.google.com/icons
APP_ICON = ":material/stethoscope:"
USER_ICON = ":material/person:"


@st.cache_data(show_spinner=False)
def count_pdf_pages(pdf_bytes: bytes) -> int | None:
    """Read and cache the number of pages so it isn't recounted on every rerun."""
    try:
        from pypdf import PdfReader

        return len(PdfReader(BytesIO(pdf_bytes)).pages)
    except Exception:
        # Let the PDF preparation step show the more useful error for a broken file.
        return None


def escape_markdown(text: str) -> str:
    """Show PDF text exactly as written: put a backslash before Markdown symbols.

    Without this, "* Small serving sizes" would turn into a bullet and "$5" would start a formula.
    """
    return re.sub(r"([\\`*_#$\[\]|>~-])", r"\\\1", text)


def render_welcome() -> None:
    """Empty state shown before a PDF is uploaded."""
    st.title("Ask your medical PDFs")
    st.markdown(
        "Upload a medical guide or reference in the sidebar. MediBot answers from that "
        "document only, and shows the pages each answer came from."
    )
    st.caption(
        ":material/upload_file: Upload  →  :material/chat: Ask in plain language  →  "
        ":material/menu_book: Check the cited pages"
    )
    features = [
        (":material/fact_check:", "Grounded answers", "Every answer cites the passages it used, with page numbers."),
        (":material/forum:", "Follow-up questions", "Ask \"what about its symptoms?\" and MediBot keeps the context."),
        (":material/document_scanner:", "Scanned PDFs too", "Pages without text are read with OCR."),
    ]
    for column, (icon, title, text) in zip(st.columns(3), features):
        with column.container(border=True, height="stretch"):
            st.markdown(f"#### {icon}")
            st.markdown(f"**{title}**")
            st.caption(text)
    st.markdown(":primary[:material/arrow_back: **Start by uploading a PDF in the sidebar.**]")


def render_sources(docs: list[Any]) -> None:
    """Show each retrieved passage as a small card: [n], its page, a snippet, and the full text."""
    # The numbers are the same [1], [2], [3] the model was told to cite.
    # The file name isn't shown: an index loaded from disk keeps the name from the first upload.
    for index, (column, doc) in enumerate(zip(st.columns(len(docs)), docs), start=1):
        page = doc.metadata.get("page")
        label = f"[{index}] · Page {page + 1}" if isinstance(page, int) else f"[{index}]"
        text = escape_markdown(doc.page_content.strip())
        snippet = text if len(text) <= 80 else text[:80].rsplit(" ", 1)[0] + "…"
        with column.container(border=True, height="stretch"):  # Equal-height cards.
            st.markdown(f"**{label}**")
            st.caption(snippet)
            with st.popover("Read", icon=":material/article:", help="Show the full passage"):
                if doc.metadata.get("ocr"):
                    st.caption("Text read with OCR")
                st.markdown(text)
