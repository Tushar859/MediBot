"""Tests for build_vectorstore in rag.py: PDF checks, page ranges, chunking and the OCR fallback.

Fake embeddings are used, and OCR is replaced by a stand-in, so neither a model download
nor a Tesseract installation is needed (this keeps the tests fast and CI-friendly).
"""

import pytest
import pytesseract
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag import build_vectorstore
from tests.conftest import make_pdf


def all_chunks(vectorstore):
    """Every chunk stored in the FAISS index, with its text and metadata."""
    return list(vectorstore.docstore._dict.values())


# --- Input checks -----------------------------------------------------------------


def test_rejects_a_file_that_is_not_a_pdf(splitter, make_embeddings):
    with pytest.raises(ValueError, match="valid PDF"):
        build_vectorstore(b"hello, I am a text file", "notes.pdf", make_embeddings(), splitter)


def test_rejects_a_non_pdf_file_name(sample_pdf, splitter, make_embeddings):
    with pytest.raises(ValueError, match="upload a PDF"):
        build_vectorstore(sample_pdf, "notes.txt", make_embeddings(), splitter)


def test_rejects_a_page_range_outside_the_pdf(sample_pdf, splitter, make_embeddings):
    # sample_pdf has 3 pages, so pages 10-20 don't exist.
    with pytest.raises(ValueError, match="outside this PDF"):
        build_vectorstore(sample_pdf, "a.pdf", make_embeddings(), splitter, page_range=(10, 20))


# --- Page metadata and page ranges ------------------------------------------------


def test_every_chunk_keeps_its_page_number_and_file_name(sample_pdf, splitter, make_embeddings):
    vectorstore = build_vectorstore(sample_pdf, "guide.pdf", make_embeddings(), splitter)

    chunks = all_chunks(vectorstore)
    assert {chunk.metadata["page"] for chunk in chunks} == {0, 1, 2}  # 0-based pages 1-3.
    assert all(chunk.metadata["source"] == "guide.pdf" for chunk in chunks)
    diabetes_chunk = next(c for c in chunks if "diabetes" in c.page_content)
    assert diabetes_chunk.metadata["page"] == 1  # Text from page 2 is labelled page 2.


def test_page_range_indexes_only_the_selected_pages(sample_pdf, splitter, make_embeddings):
    vectorstore = build_vectorstore(
        sample_pdf, "a.pdf", make_embeddings(), splitter, page_range=(2, 3)
    )

    pages = {chunk.metadata["page"] for chunk in all_chunks(vectorstore)}
    assert pages == {1, 2}  # Pages 2 and 3, still numbered as in the original PDF.


# --- Chunking -----------------------------------------------------------------------


def test_long_page_is_split_into_overlapping_chunks_that_keep_the_page(make_embeddings):
    sentence = "Eating more vegetables and less salt helps lower blood pressure. "
    long_page = make_pdf([sentence * 20])  # About 1,300 characters on one page.
    small_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)

    vectorstore = build_vectorstore(long_page, "a.pdf", make_embeddings(), small_splitter)

    chunks = all_chunks(vectorstore)
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 300 for chunk in chunks)
    assert all(chunk.metadata["page"] == 0 for chunk in chunks)


# --- OCR fallback for scanned (image-only) pages -------------------------------------


def test_blank_page_is_read_with_ocr_and_marked(monkeypatch, splitter, make_embeddings):
    # Page 2 has no text layer, like a scanned page. OCR should run only on that page.
    pdf = make_pdf(["Asthma causes wheezing.", ""])
    ocr_calls = []

    def fake_ocr(image, lang):
        ocr_calls.append(lang)
        return "Gout causes sudden joint pain."

    monkeypatch.setattr(pytesseract, "image_to_string", fake_ocr)

    vectorstore = build_vectorstore(pdf, "scan.pdf", make_embeddings(), splitter)

    assert len(ocr_calls) == 1  # The normal text page was not sent to OCR.
    scanned = next(c for c in all_chunks(vectorstore) if "Gout" in c.page_content)
    assert scanned.metadata["page"] == 1
    assert scanned.metadata["ocr"] is True


def test_missing_tesseract_gives_a_clear_error(monkeypatch, splitter, make_embeddings):
    def tesseract_not_installed(image, lang):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_string", tesseract_not_installed)

    with pytest.raises(ValueError, match="OCR isn't available"):
        build_vectorstore(make_pdf([""]), "scan.pdf", make_embeddings(), splitter)


def test_pdf_with_no_readable_text_gives_a_clear_error(monkeypatch, splitter, make_embeddings):
    monkeypatch.setattr(pytesseract, "image_to_string", lambda image, lang: "")

    with pytest.raises(ValueError, match="No readable text"):
        build_vectorstore(make_pdf(["", ""]), "blank.pdf", make_embeddings(), splitter)
