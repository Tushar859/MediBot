"""Streamlit page and session flow for MediBot."""

from __future__ import annotations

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
    APP_ICON,
    EXAMPLE_QUESTIONS,
    USER_ICON,
    count_pdf_pages,
    render_sources,
    render_welcome,
)

# Layout: the sidebar holds the PDF and controls; the main area is the chat.
st.set_page_config(
    page_title="MediBot · Medical document assistant",
    page_icon=APP_ICON,
    layout="centered",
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


def clear_chat() -> None:
    """Empty the conversation but keep the PDF."""
    st.session_state.messages = []


def queue_question(question: str) -> None:
    """Remember a sample question until the next Streamlit rerun."""
    st.session_state.pending_question = question


def choose_page_range(uploaded: Any) -> tuple[int, int] | None:
    """For long PDFs, let the user index only part of it (faster to prepare)."""
    page_count = count_pdf_pages(uploaded.getvalue())
    if not page_count:
        return None
    if page_count <= config.LARGE_PDF_PAGES:
        return (1, page_count)

    file_key = pdf_hash(uploaded.getvalue())[:12]
    quick = f"First {config.LARGE_PDF_PAGES} pages (fastest)"
    choice = st.radio(
        f"This PDF has {page_count} pages. Which pages should MediBot search?",
        [quick, "A page range", f"All {page_count} pages"],
        key=f"pdf_scope_{file_key}",
    )
    if choice == quick:
        return (1, config.LARGE_PDF_PAGES)
    if choice == "A page range":
        return st.slider(
            "Pages to search",
            min_value=1,
            max_value=page_count,
            value=(1, config.LARGE_PDF_PAGES),
            key=f"pdf_pages_{file_key}",
        )
    return (1, page_count)


def render_sidebar_upload() -> tuple[Any, tuple[int, int] | None]:
    """Top of the sidebar: the PDF uploader and page-range options."""
    with st.sidebar:
        uploaded = st.file_uploader(
            "Medical PDF",
            type=["pdf"],
            key=f"pdf_upload_{st.session_state.uploader_version}",
            help="Text PDFs and scanned PDFs both work. Scanned pages take longer.",
        )
        page_range = choose_page_range(uploaded) if uploaded else None
    return uploaded, page_range


def render_sidebar_status() -> None:
    """Middle of the sidebar: document card, question counter, and buttons."""
    vectorstore = st.session_state.vectorstore
    remaining = max(0, config.QUESTION_LIMIT - st.session_state.question_count)
    page_range = st.session_state.active_page_range
    with st.sidebar:
        with st.container(border=True):
            st.markdown(f":material/description: **{st.session_state.active_pdf_name}**")
            pages = f"Pages {page_range[0]}–{page_range[1]} · " if page_range else ""
            st.caption(f"{pages}{vectorstore.index.ntotal} passages indexed")
            if st.session_state.index_from_disk:
                st.badge("Loaded from saved index", icon=":material/bolt:", color="green")
            else:
                st.badge("Indexed and saved", icon=":material/check:", color="primary")
        st.progress(
            remaining / config.QUESTION_LIMIT,
            text=f"{remaining} of {config.QUESTION_LIMIT} questions left",
        )
        st.button(
            "Clear chat",
            icon=":material/delete_sweep:",
            on_click=clear_chat,
            disabled=not st.session_state.messages,
            width="stretch",
        )
        st.button(
            "Remove PDF",
            icon=":material/close:",
            on_click=clear_current_document,
            width="stretch",
        )


def render_sidebar_footer() -> None:
    """Notes that should always be visible."""
    with st.sidebar:
        st.divider()
        st.caption(
            ":material/info: MediBot answers only from your PDF and is not medical advice. "
            "The PDF's text index is saved on this server, so don't upload personal records."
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

        progress_area = st.empty()  # Shows the steps while working, then disappears.
        with progress_area.status("Preparing your PDF…", expanded=True) as status:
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
        progress_area.empty()
        st.toast(done_label, icon=":material/check_circle:")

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
    avatar = APP_ICON if message["role"] == "assistant" else USER_ICON
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("search_query"):
            st.caption(f":material/search: Searched the document for: {message['search_query']}")
        st.markdown(message["content"])
        if message.get("invalid_citations"):
            numbers = ", ".join(f"[{n}]" for n in message["invalid_citations"])
            st.warning(
                f"The answer cites {numbers}, which doesn't match any retrieved source. "
                "Treat that part with caution.",
                icon=":material/warning:",
            )
        if message.get("sources"):
            render_sources(message["sources"])


def render_chat(api_key: str) -> None:
    """Display chat history, sample prompts, and the question input."""
    # The demo cap is tracked for this visitor's current Streamlit session.
    remaining = max(0, config.QUESTION_LIMIT - st.session_state.question_count)

    # Repaint saved turns after each Streamlit rerun.
    for message in st.session_state.messages:
        render_message(message)

    if not st.session_state.messages and remaining:
        st.subheader(f"Ask about {st.session_state.active_pdf_name}")
        st.caption("Try one of these, or type your own question below.")
        with st.container(horizontal=True):  # Buttons sit in a row and wrap when space runs out.
            for index, sample in enumerate(EXAMPLE_QUESTIONS):
                st.button(
                    sample,
                    key=f"sample_{index}",
                    icon=":material/chat_bubble:",
                    on_click=queue_question,
                    args=(sample,),
                )

    if not remaining:
        st.info(
            f"You've used the {config.QUESTION_LIMIT}-question demo limit for this session.",
            icon=":material/hourglass_empty:",
        )
        return

    # Read either typed text or a sample button, then clear the queued sample.
    question = st.chat_input("Ask about your document…")
    queued_question = st.session_state.pending_question
    st.session_state.pending_question = None
    question = question or queued_question
    if not question:
        return

    with st.chat_message("user", avatar=USER_ICON):
        st.markdown(question)
    with st.chat_message("assistant", avatar=APP_ICON):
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
                st.caption(f":material/search: Searched the document for: {rewritten}")
            # Steps 2-4: prompt -> LLM -> parser, streamed to the screen as it is written.
            answer = st.write_stream(
                build_answer_chain(llm).stream(
                    {"sources": format_sources(sources), "question": search_query}
                )
            )
        except Exception as exc:
            st.error(friendly_error_message(exc), icon=":material/error:")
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
    """Draw the page: sidebar (PDF and controls) on the left, chat in the main area."""
    initialize_session()
    st.sidebar.markdown(f"## {APP_ICON} MediBot")
    st.sidebar.caption("Answers from your medical PDFs, with page citations.")

    api_key = get_groq_api_key()
    if not api_key:
        st.error(
            "MediBot's chat service isn't configured. Add `GROQ_API_KEY` to "
            "`.streamlit/secrets.toml` (local) or to the app's Secrets settings (Streamlit Cloud). "
            "Get a free key at https://console.groq.com/keys",
            icon=":material/key_off:",
        )
        return

    uploaded, page_range = render_sidebar_upload()
    if not uploaded:
        render_welcome()
        render_sidebar_footer()
        return

    prepare_document(uploaded, page_range)
    render_sidebar_status()
    render_sidebar_footer()
    render_chat(api_key)


if __name__ == "__main__":
    main()
