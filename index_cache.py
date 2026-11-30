"""Save FAISS indexes to disk so the same PDF is never embedded twice.

How it works:
1. Hash the PDF bytes (SHA-256). Same file content -> same hash, whatever the file is called.
2. Build a folder name from the hash, the page range and the chunk settings.
3. If that folder holds a complete, matching index, load it (no embedding work).
   Otherwise build the index from the PDF and save it there for next time.

Each folder contains:
    index.faiss  - the vectors (written by FAISS)
    index.pkl    - the chunk texts and page numbers (written with Python's pickle)
    info.json    - written LAST; its presence means "this save finished"

Security note: index.pkl is a pickle file, and loading a pickle can run code hidden inside it.
That is why LangChain makes us pass allow_dangerous_deserialization=True. It is safe here only
because we load files that this app wrote itself, into a folder named by a hash the app
computed. Never point load_saved_index at index files downloaded or uploaded from elsewhere.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import config
from rag import build_vectorstore

INFO_FILE = "info.json"


def pdf_hash(pdf_bytes: bytes) -> str:
    """Fingerprint of the PDF's content: identical files always give the same 64-character hash."""
    return hashlib.sha256(pdf_bytes).hexdigest()


def index_settings() -> dict:
    """Settings that change the index. If any of them change, the old saved index is not reused."""
    return {
        "embedding_model": config.EMBEDDING_MODEL,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
    }


def cache_folder(
    pdf_hash_value: str, page_range: tuple[int, int] | None, cache_root: str | Path
) -> Path:
    """Folder for one PDF + page range + chunk settings, e.g. 3f2a…_pages-1-50_chunks-500-50."""
    pages = f"pages-{page_range[0]}-{page_range[1]}" if page_range else "pages-all"
    chunks = f"chunks-{config.CHUNK_SIZE}-{config.CHUNK_OVERLAP}"
    return Path(cache_root) / f"{pdf_hash_value[:16]}_{pages}_{chunks}"


def save_index(vectorstore: Any, folder: Path, filename: str) -> None:
    """Write the index files, then info.json last as a 'save completed' marker."""
    # Remove any half-written leftovers first so old and new files never mix.
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    vectorstore.save_local(str(folder))
    info = {
        **index_settings(),
        "filename": filename,
        "chunk_count": vectorstore.index.ntotal,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (folder / INFO_FILE).write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_saved_index(folder: Path, embeddings: Any) -> Any | None:
    """Load a saved index, or return None if it is missing, unfinished, outdated or corrupted."""
    from langchain_community.vectorstores import FAISS

    info_path = folder / INFO_FILE
    if not info_path.is_file():
        return None  # Never saved, or the save was interrupted before info.json was written.
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        saved_settings = {key: info.get(key) for key in index_settings()}
        if saved_settings != index_settings():
            return None  # Built with a different embedding model or chunk size.
        # Safe only because this folder was written by save_index above (see module docstring).
        return FAISS.load_local(str(folder), embeddings, allow_dangerous_deserialization=True)
    except Exception:
        return None  # Damaged files: the caller will rebuild and overwrite them.


def load_or_build_index(
    pdf_bytes: bytes,
    filename: str,
    embeddings: Any,
    splitter: Any,
    page_range: tuple[int, int] | None = None,
    on_stage: Callable[[str], None] | None = None,
    cache_root: str | Path = config.INDEX_CACHE_DIR,
) -> tuple[Any, bool]:
    """Return (vectorstore, loaded_from_disk). Builds and saves the index only when needed."""
    folder = cache_folder(pdf_hash(pdf_bytes), page_range, cache_root)

    if on_stage:
        on_stage("Looking for a saved index of this PDF…")
    vectorstore = load_saved_index(folder, embeddings)
    if vectorstore is not None:
        return vectorstore, True

    vectorstore = build_vectorstore(
        pdf_bytes, filename, embeddings, splitter, page_range=page_range, on_stage=on_stage
    )
    try:
        save_index(vectorstore, folder, filename)
    except OSError:
        pass  # Disk full or read-only: the app still works, it just won't skip work next time.
    return vectorstore, False
