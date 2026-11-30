"""Tests for the answering half of rag.py. None of them call the real Groq API."""

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import config
from rag import (
    build_answer_chain,
    find_invalid_citations,
    format_sources,
    page_label,
    retrieve_sources,
)


def make_doc(text: str, page: int | None) -> Document:
    """A retrieved chunk as LangChain stores it: text plus a 0-based page number."""
    metadata = {"source": "test.pdf"}
    if page is not None:
        metadata["page"] = page
    return Document(page_content=text, metadata=metadata)


# --- Sources and page numbers ---------------------------------------------------


def test_format_sources_numbers_chunks_and_converts_pages_to_1_based():
    # PyPDFLoader stores page 0 for the first page; readers expect "page 1".
    docs = [make_doc("Asthma causes wheezing.", 0), make_doc("Insulin treats diabetes.", 4)]

    text = format_sources(docs)

    assert "[1] (page 1)\nAsthma causes wheezing." in text
    assert "[2] (page 5)\nInsulin treats diabetes." in text


def test_page_label_handles_missing_page_metadata():
    # We must never invent a page number when the metadata doesn't have one.
    assert page_label(make_doc("text", None)) == "page unknown"


def test_retrieve_sources_asks_the_vector_store_for_top_k_chunks():
    # A fake vector store that records what it was asked for.
    class FakeVectorStore:
        def similarity_search(self, query, k):
            self.query, self.k = query, k
            return [make_doc("chunk", 0)]

    store = FakeVectorStore()
    result = retrieve_sources(store, "What is asthma?")

    assert store.query == "What is asthma?"
    assert store.k == config.TOP_K
    assert len(result) == 1


# --- Citation checking ------------------------------------------------------------


def test_find_invalid_citations_flags_numbers_with_no_matching_source():
    answer = "Wheezing is common [1]. Steroids help [2]. It is curable [5]."
    assert find_invalid_citations(answer, source_count=3) == [5]


def test_find_invalid_citations_accepts_valid_or_missing_citations():
    assert find_invalid_citations("Wheezing [1][3], cough [2].", source_count=3) == []
    assert find_invalid_citations("No citations here.", source_count=3) == []


def test_find_invalid_citations_also_reads_full_width_brackets():
    # GPT-OSS sometimes writes 【1】 instead of [1]; a fake 【7】 must still be caught.
    assert find_invalid_citations("Headache 【1】 and fatigue 【7】.", source_count=3) == [7]


def test_find_invalid_citations_flags_zero_and_reports_each_number_once():
    assert find_invalid_citations("Bad [0] and [4] and [4] again.", source_count=3) == [0, 4]


# --- The LCEL chain (prompt -> LLM -> parser) -------------------------------------


def test_answer_chain_puts_sources_and_question_into_the_prompt():
    # A stand-in LLM that records the messages it receives and returns a fixed reply.
    received = {}

    def fake_llm(prompt_value):
        received["messages"] = prompt_value.to_messages()
        return AIMessage(content="Insulin is a treatment [1].")

    chain = build_answer_chain(RunnableLambda(fake_llm))
    sources = format_sources([make_doc("Diabetes is treated with insulin.", 1)])

    answer = chain.invoke({"sources": sources, "question": "How is diabetes treated?"})

    system_message, user_message = received["messages"]
    assert "[1] (page 2)\nDiabetes is treated with insulin." in system_message.content
    assert user_message.content == "How is diabetes treated?"
    # StrOutputParser turned the AI message into a plain string.
    assert answer == "Insulin is a treatment [1]."


def test_answer_chain_streams_the_reply_in_pieces():
    # FakeListChatModel streams its reply one character at a time, like a real streaming LLM.
    chain = build_answer_chain(FakeListChatModel(responses=["Asthma causes wheezing [1]."]))

    pieces = list(chain.stream({"sources": "[1] (page 1)\nAsthma...", "question": "Symptoms?"}))

    assert len(pieces) > 1
    assert "".join(pieces) == "Asthma causes wheezing [1]."
