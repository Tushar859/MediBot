"""Streamlit page and session flow for MediBot."""

from __future__ import annotations

import html
import os
from typing import Any

import groq
import streamlit as st

import config
from index_cache import load_or_build_index, pdf_hash
from rag import (
    build_answer_chain,
    build_rewrite_chain,
    create_llm,
    find_invalid_citations,
    format_sources,
    make_search_query,
    recent_history,
    retrieve_sources,
)
from ui import (
    EXAMPLE_QUESTIONS,
    count_pdf_pages,
    render_disclaimer,
    render_examples,
    render_page_header,
    render_sources,
)


# Set the browser tab title, icon, and wide layout before drawing the page.
st.set_page_config(
    page_title="MediBot | Medical Knowledge Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading the document search model…")
def load_embeddings() -> Any:
    """Load the sentence embedding model once and reuse it in this app process."""
    # This model turns text into vectors that FAISS can search by meaning.
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_groq_api_key() -> str:
    """Read the Groq API key from Streamlit secrets, or from an environment variable."""
    # st.secrets reads .streamlit/secrets.toml locally, or the app's Secrets settings when deployed.
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:  # No secrets file at all.
        key = ""
    return str(key or os.getenv("GROQ_API_KEY", "")).strip()


def initialize_session() -> None:
    """Set default values used to remember the current chat and PDF."""
    # Streamlit reruns this script after interactions, so session state keeps data between reruns.
    defaults = {
        "messages": [],
        "active_document_key": None,
        "active_pdf_name": None,
        "active_page_range": None,
        "vectorstore": None,
        "index_from_disk": False,
        "question_count": 0,
        "pending_question": None,
        "uploader_version": 0,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def clear_current_document() -> None:
    """Forget the current PDF and chat when the user removes the upload."""
    # Uploader values are read-only, so a new widget key is how Streamlit empties it.
    st.session_state.uploader_version += 1
    st.session_state.active_document_key = None
    st.session_state.active_pdf_name = None
    st.session_state.active_page_range = None
    st.session_state.vectorstore = None
    st.session_state.messages = []
    st.session_state.pending_question = None


def queue_question(question: str) -> None:
    """Remember a sample question until the next Streamlit rerun."""
    st.session_state.pending_question = question


def render_upload_section() -> tuple[Any, tuple[int, int] | None]:
    """Show the PDF uploader and return the upload plus selected page range."""
    # The upload panel returns the selected PDF to the rest of the app.
    with st.container(border=True):
        st.markdown('<div class="step-label">Step 1 · Add your reference</div>', unsafe_allow_html=True)
        st.subheader("Start with a reference PDF")
        st.markdown(
            '<div class="muted-copy">Choose a medical encyclopedia or another trusted reference. '
            "MediBot prepares it for search in this session.</div>",
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            label_visibility="collapsed",
            key=f"pdf_upload_{st.session_state.uploader_version}",
        )
        file_col, action_col = st.columns([3, 1])
        if uploaded:
            size_mb = uploaded.size / (1024 * 1024)
            file_col.markdown(
                f'<div class="document-meta">📄 <b>{html.escape(uploaded.name)}</b> · {size_mb:.2f} MB</div>',
                unsafe_allow_html=True,
            )
            action_col.button("Remove PDF", on_click=clear_current_document, use_container_width=True)
            page_count = count_pdf_pages(uploaded.getvalue())
            page_range = None
            if page_count and page_count > config.LARGE_PDF_PAGES:
                file_key = pdf_hash(uploaded.getvalue())[:12]
                choice = st.radio(
                    f"Choose how much of this {page_count}-page PDF to prepare",
                    [
                        "Quick start · first 50 pages",
                        "Choose a page range",
                        f"Full document · all {page_count} pages",
                    ],
                    horizontal=True,
                    key=f"pdf_scope_{file_key}",
                )
                if choice.startswith("Quick start"):
                    page_range = (1, 50)
                    st.caption(
                        "Quick start searches pages 1–50 only. Choose Full document if your answer "
                        "may be later in the PDF."
                    )
                elif choice.startswith("Choose"):
                    page_range = st.slider(
                        "Select the pages to search",
                        min_value=1,
                        max_value=page_count,
                        value=(1, min(50, page_count)),
                        key=f"pdf_pages_{file_key}",
                    )
                    st.caption(
                        f"MediBot will search pages {page_range[0]}–{page_range[1]} only. "
                        "Use the full-document option to include every page."
                    )
                else:
                    page_range = (1, page_count)
                    st.caption("The full document is selected; scanned PDFs may take longer to prepare.")
            elif page_count:
                page_range = (1, page_count)
                st.caption(f"{page_count} pages will be prepared.")
        else:
            page_range = None
            file_col.caption("Text PDFs and scanned PDFs are supported. Scanned pages may take longer to read.")
        st.caption(
            "The PDF's text index is saved on this server so a re-upload loads faster. "
            "Don't upload personal medical records."
        )
    return uploaded, page_range


def render_get_started_section() -> None:
    """Explain the two steps in plain language."""
    with st.container(border=True):
        st.markdown('<div class="step-label">Step 2 · Ask</div>', unsafe_allow_html=True)
        st.subheader("Get started")
        st.markdown(
            '<div class="muted-copy">After the PDF is ready, ask your own question or choose an '
            "example below. Answers include the passages and page numbers used.</div>",
            unsafe_allow_html=True,
        )


def prepare_document(uploaded: Any, page_range: tuple[int, int] | None) -> None:
    """Get a search index for the selected PDF: from this session, from disk, or built fresh.

    Two different caches are involved:
    - st.session_state keeps the index in memory for this browser tab, so follow-up questions
      don't even touch the disk. It is lost when the tab closes or the server restarts.
    - index_cache saves the index to disk, so the same PDF uploaded later (even after a
      restart) loads in seconds instead of being embedded again.
    """
    pdf_bytes = uploaded.getvalue()
    document_key = f"{pdf_hash(pdf_bytes)}:{page_range or 'all'}"
    if st.session_state.active_document_key == document_key:
        return

    # Drop the previous document before processing so it cannot be used by mistake.
    st.session_state.vectorstore = None
    st.session_state.active_document_key = None
    st.session_state.active_pdf_name = None
    st.session_state.active_page_range = None
    st.session_state.messages = []

    # Build a fresh index and show which real processing step is underway.
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        with st.status("Preparing your PDF…", expanded=True) as status:
            status.update(label="Loading the document search model…", state="running")
            embeddings = load_embeddings()
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
            )

            def show_stage(label: str) -> None:
                status.update(label=label, state="running")

            if page_range:
                status.update(
                    label=f"Preparing PDF pages {page_range[0]}–{page_range[1]}…",
                    state="running",
                )
            vectorstore, from_disk = load_or_build_index(
                pdf_bytes,
                uploaded.name,
                embeddings,
                splitter,
                page_range=page_range,
                on_stage=show_stage,
            )
            done_label = "Loaded the saved index" if from_disk else "PDF indexed and saved"
            status.update(label=done_label, state="complete", expanded=False)

        st.session_state.vectorstore = vectorstore
        st.session_state.index_from_disk = from_disk
        st.session_state.active_document_key = document_key
        st.session_state.active_pdf_name = uploaded.name
        st.session_state.active_page_range = page_range
    except ValueError as exc:
        st.error(f"Couldn't prepare this PDF: {exc}")
        st.stop()
    except Exception:
        st.error(
            "Couldn't read this PDF. Check that it opens normally, isn't password-protected, "
            "and try uploading it again."
        )
        st.stop()


def friendly_error_message(exc: Exception) -> str:
    """Turn a technical API error into a message a visitor can act on."""
    if isinstance(exc, groq.AuthenticationError):
        return "The Groq API key was rejected. The app owner should check GROQ_API_KEY."
    if isinstance(exc, groq.RateLimitError):
        return "The free Groq usage limit was reached. Please wait a minute and try again."
    if isinstance(exc, groq.APIConnectionError):
        return "Couldn't reach Groq. Check your internet connection and try again."
    if isinstance(exc, groq.APIStatusError):
        return f"Groq returned an error (status {exc.status_code}). Please try again shortly."
    return "Something went wrong while answering. Please try again."


def render_message(message: dict) -> None:
    """Draw one saved chat turn: the text, any citation warning, and the sources."""
    with st.chat_message(message["role"]):
        if message.get("search_query"):
            st.caption(f"🔎 Searched the document for: {message['search_query']}")
        st.markdown(message["content"])
        if message.get("invalid_citations"):
            numbers = ", ".join(f"[{n}]" for n in message["invalid_citations"])
            st.warning(
                f"The answer cites {numbers}, which doesn't match any retrieved source. "
                "Treat that part with caution."
            )
        if message.get("sources"):
            render_sources(message["sources"])


def render_chat(api_key: str) -> None:
    """Display chat history, sample prompts, and the question input."""
    # The demo cap is tracked for this visitor's current Streamlit session.
    remaining = max(0, config.QUESTION_LIMIT - st.session_state.question_count)
    title_col, limit_col, clear_col = st.columns([3, 1.5, 1])
    page_range = st.session_state.active_page_range
    page_label = f" · pages {page_range[0]}–{page_range[1]}" if page_range else ""
    title_col.markdown(f"### Chat about {st.session_state.active_pdf_name}{page_label}")
    limit_col.caption(f"{remaining} / {config.QUESTION_LIMIT} questions left")
    if st.session_state.messages:
        clear_col.button(
            "Clear chat", on_click=st.session_state.messages.clear, use_container_width=True
        )

    # Repaint saved turns after each Streamlit rerun.
    for message in st.session_state.messages:
        render_message(message)

    if not st.session_state.messages and remaining:
        st.markdown("**Choose a sample question to get started**")
        columns = st.columns(3)
        for index, (column, sample) in enumerate(zip(columns, EXAMPLE_QUESTIONS)):
            column.button(
                sample,
                key=f"sample_{index}",
                on_click=queue_question,
                args=(sample,),
                use_container_width=True,
            )

    if not remaining:
        st.info(f"You've used the {config.QUESTION_LIMIT}-question demo limit for this session.")
        return

    # Read either typed text or a sample button, then clear the queued sample.
    question = st.chat_input("Ask a question about the uploaded reference…")
    queued_question = st.session_state.pending_question
    st.session_state.pending_question = None
    question = question or queued_question
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            llm = create_llm(api_key)
            # Step 0: turn a follow-up like "What are its symptoms?" into a standalone question.
            # Skipped (no API call) for the first question of a chat.
            history = recent_history(st.session_state.messages)
            with st.spinner("Searching the document…"):
                search_query = make_search_query(question, history, build_rewrite_chain(llm))
                # Step 1: retrieve the closest chunks. We keep them to show as sources.
                sources = retrieve_sources(st.session_state.vectorstore, search_query)
            rewritten = search_query if search_query != question else None
            if rewritten:
                st.caption(f"🔎 Searched the document for: {rewritten}")
            # Steps 2-4: prompt -> LLM -> parser, streamed to the screen as it is written.
            answer = st.write_stream(
                build_answer_chain(llm).stream(
                    {"sources": format_sources(sources), "question": search_query}
                )
            )
        except Exception as exc:
            st.error(friendly_error_message(exc))
            return  # A failed answer is not saved and does not use up a question.

    # Save the finished turn, then rerun so the history (and counter) redraw cleanly.
    st.session_state.question_count += 1
    st.session_state.messages.append({"role": "user", "content": question})
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "search_query": rewritten,
            "sources": sources,
            "invalid_citations": find_invalid_citations(answer, len(sources)),
        }
    )
    st.rerun()


def main() -> None:
    """Run the page in order: layout, upload, index, then chat."""
    # Page order: welcome and upload, then PDF preparation, then chat.
    initialize_session()
    render_page_header()

    api_key = get_groq_api_key()
    if not api_key:
        st.error(
            "MediBot's chat service isn't configured. Add `GROQ_API_KEY` to "
            "`.streamlit/secrets.toml` (local) or to the app's Secrets settings (Streamlit Cloud). "
            "Get a free key at https://console.groq.com/keys"
        )
        return

    uploaded, page_range = render_upload_section()
    render_get_started_section()
    render_disclaimer()

    if not uploaded:
        # Preview cards only; once a PDF is ready the same questions become clickable buttons.
        render_examples()
        st.info("Upload a PDF to prepare the reference and start asking questions.")
        return

    prepare_document(uploaded, page_range)
    reused = " · loaded from saved index, no re-embedding" if st.session_state.index_from_disk else ""
    st.success(f"Document ready: **{st.session_state.active_pdf_name}**{reused}")
    render_chat(api_key)


if __name__ == "__main__":
    main()
