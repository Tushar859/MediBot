"""Tests for follow-up question support in rag.py. No real API calls are made."""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

import config
from rag import build_rewrite_chain, make_search_query, recent_history


def chat(*pairs):
    """Build saved chat messages the way app.py stores them, from (question, answer) pairs."""
    messages = []
    for question, answer in pairs:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer, "sources": ["(not sent)"]})
    return messages


# --- recent_history ---------------------------------------------------------------


def test_recent_history_converts_roles_and_keeps_only_text():
    history = recent_history(chat(("What is asthma?", "A lung condition [1].")))

    assert history == [
        HumanMessage(content="What is asthma?"),
        AIMessage(content="A lung condition [1]."),
    ]


def test_recent_history_keeps_only_the_last_few_turns():
    messages = chat(*[(f"question {n}", f"answer {n}") for n in range(1, 6)])

    history = recent_history(messages, max_turns=2)

    assert [m.content for m in history] == ["question 4", "answer 4", "question 5", "answer 5"]


def test_recent_history_shortens_long_answers():
    long_answer = "x" * (config.HISTORY_ANSWER_CHARS + 500)

    history = recent_history(chat(("Summarize", long_answer)))

    assert len(history[1].content) == config.HISTORY_ANSWER_CHARS


# --- make_search_query --------------------------------------------------------------


def test_first_question_is_used_as_is_without_calling_the_model():
    def must_not_be_called(_):
        raise AssertionError("The rewriter should not run when there is no history.")

    query = make_search_query("What is asthma?", [], RunnableLambda(must_not_be_called))

    assert query == "What is asthma?"


def test_follow_up_question_is_replaced_by_the_rewritten_query():
    rewriter = build_rewrite_chain(FakeListChatModel(responses=["What are the symptoms of asthma?"]))
    history = recent_history(chat(("What is asthma?", "A lung condition [1].")))

    query = make_search_query("What are its symptoms?", history, rewriter)

    assert query == "What are the symptoms of asthma?"


def test_empty_rewrite_falls_back_to_the_original_question():
    rewriter = build_rewrite_chain(FakeListChatModel(responses=["   "]))
    history = recent_history(chat(("What is asthma?", "A lung condition [1].")))

    assert make_search_query("What are its symptoms?", history, rewriter) == "What are its symptoms?"


def test_rewrite_prompt_contains_the_history_and_the_new_question():
    received = {}

    def fake_llm(prompt_value):
        received["messages"] = prompt_value.to_messages()
        return AIMessage(content="What are the symptoms of asthma?")

    history = recent_history(chat(("What is asthma?", "A lung condition [1].")))
    make_search_query("What are its symptoms?", history, build_rewrite_chain(RunnableLambda(fake_llm)))

    system, past_question, past_answer, latest = received["messages"]
    assert "standalone" in system.content
    assert past_question.content == "What is asthma?"
    assert past_answer.content == "A lung condition [1]."
    assert latest.content == "Latest question: What are its symptoms?"
