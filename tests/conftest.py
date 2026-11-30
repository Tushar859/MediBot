"""Shared test helpers: a tiny PDF maker and a fake embedding model that counts its calls."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def make_pdf(page_texts: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of text per page (no extra libraries needed)."""
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        None,  # The page list is filled in once we know the page object numbers.
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    page_refs = []
    for text in page_texts:
        stream = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {len(objects)} 0 R >>"
        )
        page_refs.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(page_refs)} >>"

    pdf, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref_start = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    pdf += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF".encode()
    return pdf


class CountingFakeEmbeddings(DeterministicFakeEmbedding):
    """Fake embeddings (same text -> same vector) that count how many chunks were embedded."""

    embedded_chunks: int = 0

    def embed_documents(self, texts):
        self.embedded_chunks += len(texts)
        return super().embed_documents(texts)


@pytest.fixture
def sample_pdf() -> bytes:
    return make_pdf(
        [
            "Asthma causes wheezing, coughing and shortness of breath.",
            "Type 2 diabetes is treated with diet, exercise, metformin and insulin.",
            "Migraine causes a throbbing headache and sensitivity to light.",
        ]
    )


@pytest.fixture
def splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )


@pytest.fixture
def make_embeddings():
    """Call make_embeddings() to get a fresh fake model with its counter at zero."""
    return lambda: CountingFakeEmbeddings(size=32)
