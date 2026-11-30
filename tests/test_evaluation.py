"""Tests for the Hit@k evaluation logic. A fake vector store is used, so nothing is downloaded."""

import json

import pytest
from langchain_core.documents import Document

from evaluation.evaluate_retrieval import (
    DEFAULT_QUESTIONS,
    evaluate,
    hit_rate,
    is_hit,
    load_questions,
    retrieved_pages,
)


def doc_on_page(page_number: int) -> Document:
    """A chunk from a given 1-based PDF page (stored 0-based, like PyPDFLoader does)."""
    return Document(page_content="text", metadata={"page": page_number - 1})


def test_retrieved_pages_converts_to_the_page_numbers_the_app_shows():
    assert retrieved_pages([doc_on_page(18), doc_on_page(7)]) == [18, 7]


def test_is_hit_checks_only_the_first_k_results():
    pages = [22, 18, 7]
    assert is_hit(pages, expected_pages=[18], k=3) is True
    assert is_hit(pages, expected_pages=[18], k=1) is False  # Page 18 is 2nd, not 1st.
    assert is_hit(pages, expected_pages=[40], k=3) is False


def test_is_hit_accepts_any_of_several_expected_pages():
    # Some answers appear on more than one page; finding either one counts.
    assert is_hit([32, 5, 9], expected_pages=[14, 32], k=3) is True


def test_evaluate_and_hit_rate_with_a_fake_vector_store():
    class FakeVectorStore:
        answers = {"q1": [18, 22, 7], "q2": [5, 6, 30]}

        def similarity_search(self, query, k):
            return [doc_on_page(p) for p in self.answers[query][:k]]

    questions = [
        {"id": 1, "question": "q1", "expected_pages": [18], "verified": True},
        {"id": 2, "question": "q2", "expected_pages": [29], "verified": True},
    ]

    results = evaluate(FakeVectorStore(), questions, k=3)

    assert results[0]["retrieved_pages"] == [18, 22, 7]
    assert [r["hit_at_3"] for r in results] == [True, False]
    assert hit_rate(results, "hit_at_3") == 0.5
    assert hit_rate(results, "hit_at_1") == 0.5


def test_load_questions_rejects_an_entry_without_expected_pages(tmp_path):
    bad_file = tmp_path / "questions.json"
    bad_file.write_text(json.dumps({"questions": [
        {"id": 1, "question": "q", "expected_pages": [], "verified": False}
    ]}))

    with pytest.raises(ValueError, match="no expected pages"):
        load_questions(bad_file)


def test_the_real_question_file_is_valid():
    questions = load_questions(DEFAULT_QUESTIONS)

    assert len(questions) == 20
    assert len({q["id"] for q in questions}) == 20  # No duplicate ids.
