"""Tests for the disk cache in index_cache.py. Fake embeddings are used, so nothing is downloaded."""

from index_cache import cache_folder, load_or_build_index, pdf_hash
from tests.conftest import make_pdf


def test_pdf_hash_depends_on_content_not_on_anything_else():
    same_a = pdf_hash(b"%PDF-1.4 same bytes")
    same_b = pdf_hash(b"%PDF-1.4 same bytes")
    different = pdf_hash(b"%PDF-1.4 other bytes")

    assert same_a == same_b
    assert same_a != different
    assert len(same_a) == 64  # SHA-256 written as hexadecimal.


def test_cache_folder_separates_page_ranges(tmp_path):
    digest = pdf_hash(b"pdf")
    first_50 = cache_folder(digest, (1, 50), tmp_path)
    all_pages = cache_folder(digest, None, tmp_path)

    assert first_50 != all_pages
    assert "pages-1-50" in first_50.name


def test_first_upload_builds_and_saves_the_index(tmp_path, sample_pdf, splitter, make_embeddings):
    embeddings = make_embeddings()

    vectorstore, from_disk = load_or_build_index(
        sample_pdf, "test.pdf", embeddings, splitter, cache_root=tmp_path
    )

    assert from_disk is False
    assert embeddings.embedded_chunks > 0  # Real embedding work was done.
    folder = cache_folder(pdf_hash(sample_pdf), None, tmp_path)
    assert {"index.faiss", "index.pkl", "info.json"} <= {f.name for f in folder.iterdir()}


def test_second_upload_loads_from_disk_without_embedding_again(
    tmp_path, sample_pdf, splitter, make_embeddings
):
    load_or_build_index(sample_pdf, "test.pdf", make_embeddings(), splitter, cache_root=tmp_path)

    fresh_embeddings = make_embeddings()
    vectorstore, from_disk = load_or_build_index(
        sample_pdf, "renamed.pdf", fresh_embeddings, splitter, cache_root=tmp_path
    )

    assert from_disk is True
    assert fresh_embeddings.embedded_chunks == 0  # The whole point of the cache.
    # The loaded index still has the chunk text and the page numbers.
    pages = {doc.metadata["page"] for doc in vectorstore.docstore._dict.values()}
    assert pages == {0, 1, 2}


def test_different_pdf_does_not_reuse_another_pdfs_index(
    tmp_path, sample_pdf, splitter, make_embeddings
):
    load_or_build_index(sample_pdf, "a.pdf", make_embeddings(), splitter, cache_root=tmp_path)

    other_pdf = make_pdf(["Hypertension means high blood pressure."])
    _, from_disk = load_or_build_index(
        other_pdf, "b.pdf", make_embeddings(), splitter, cache_root=tmp_path
    )

    assert from_disk is False


def test_corrupted_index_is_rebuilt_instead_of_crashing(
    tmp_path, sample_pdf, splitter, make_embeddings
):
    load_or_build_index(sample_pdf, "test.pdf", make_embeddings(), splitter, cache_root=tmp_path)
    folder = cache_folder(pdf_hash(sample_pdf), None, tmp_path)
    (folder / "index.faiss").write_bytes(b"this is not a faiss index")

    embeddings = make_embeddings()
    vectorstore, from_disk = load_or_build_index(
        sample_pdf, "test.pdf", embeddings, splitter, cache_root=tmp_path
    )

    assert from_disk is False
    assert embeddings.embedded_chunks > 0
    # The rebuilt index was saved again, so the next upload is a cache hit.
    _, next_time = load_or_build_index(
        sample_pdf, "test.pdf", make_embeddings(), splitter, cache_root=tmp_path
    )
    assert next_time is True


def test_unfinished_save_without_info_file_is_ignored(
    tmp_path, sample_pdf, splitter, make_embeddings
):
    load_or_build_index(sample_pdf, "test.pdf", make_embeddings(), splitter, cache_root=tmp_path)
    folder = cache_folder(pdf_hash(sample_pdf), None, tmp_path)
    (folder / "info.json").unlink()  # Simulate the app stopping halfway through a save.

    _, from_disk = load_or_build_index(
        sample_pdf, "test.pdf", make_embeddings(), splitter, cache_root=tmp_path
    )

    assert from_disk is False


def test_changed_embedding_model_forces_a_rebuild(
    tmp_path, sample_pdf, splitter, make_embeddings, monkeypatch
):
    load_or_build_index(sample_pdf, "test.pdf", make_embeddings(), splitter, cache_root=tmp_path)

    # Same folder, but the saved info.json says it was built with another embedding model.
    import config

    monkeypatch.setattr(config, "EMBEDDING_MODEL", "some-other-model")
    _, from_disk = load_or_build_index(
        sample_pdf, "test.pdf", make_embeddings(), splitter, cache_root=tmp_path
    )

    assert from_disk is False
