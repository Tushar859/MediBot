"""Measure how well MediBot's retrieval finds the right page — no LLM calls, so it costs nothing.

Hit@k for one question:  1 if ANY of the top-k retrieved chunks comes from an expected page, else 0.
Hit@k for the dataset:   (number of questions that were hits) / (number of questions).

Example: expected page 18, retrieved pages [22, 18, 7]  ->  Hit@1 = 0, Hit@3 = 1.

Run from the project folder:
    python -m evaluation.evaluate_retrieval
    python -m evaluation.evaluate_retrieval --chunk-sizes 500 --details
    python -m evaluation.evaluate_retrieval --verified-only
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import config

HERE = Path(__file__).resolve().parent
DEFAULT_QUESTIONS = HERE / "questions.json"
DEFAULT_PDF = HERE.parent / "data" / "new_dash.pdf"
REQUIRED_FIELDS = {"id", "question", "expected_pages", "verified"}


# --- Small pure functions (easy to test) -------------------------------------------


def load_questions(path: Path) -> list[dict]:
    """Read the question file and check every entry has the fields we need."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = data["questions"]
    for item in questions:
        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            raise ValueError(f"Question {item.get('id', '?')} is missing: {sorted(missing)}")
        if not item["expected_pages"]:
            raise ValueError(f"Question {item['id']} has no expected pages.")
    return questions


def retrieved_pages(docs: list[Any]) -> list[int]:
    """1-based PDF page of each retrieved chunk, in rank order (same numbers the app shows)."""
    return [doc.metadata["page"] + 1 for doc in docs]


def is_hit(pages: list[int], expected_pages: list[int], k: int) -> bool:
    """True if any of the first k retrieved pages is one of the expected pages."""
    return any(page in expected_pages for page in pages[:k])


def evaluate(vectorstore: Any, questions: list[dict], k: int = config.TOP_K) -> list[dict]:
    """Search for every question and record which pages came back and whether it was a hit."""
    results = []
    for item in questions:
        pages = retrieved_pages(vectorstore.similarity_search(item["question"], k=k))
        results.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected_pages": item["expected_pages"],
                "retrieved_pages": pages,
                "hit_at_1": is_hit(pages, item["expected_pages"], 1),
                f"hit_at_{k}": is_hit(pages, item["expected_pages"], k),
            }
        )
    return results


def hit_rate(results: list[dict], key: str) -> float:
    """Fraction of questions that were hits, e.g. 17 hits out of 20 -> 0.85."""
    return sum(result[key] for result in results) / len(results) if results else 0.0


# --- Running the experiment ---------------------------------------------------------


def build_index(pdf_bytes: bytes, embeddings: Any, chunk_size: int, chunk_overlap: int) -> Any:
    """Build a fresh in-memory index (the disk cache is skipped so every run is comparable)."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from rag import build_vectorstore

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return build_vectorstore(pdf_bytes, "sample.pdf", embeddings, splitter)


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Hit@1 and Hit@3 of MediBot's retrieval.")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--chunk-sizes", type=int, nargs="+", default=[300, 500, 800])
    parser.add_argument("--verified-only", action="store_true", help="Skip unverified questions.")
    parser.add_argument("--details", action="store_true", help="Show every question's result.")
    args = parser.parse_args()

    if not args.pdf.is_file():
        raise SystemExit(f"PDF not found: {args.pdf}. See the README section 'Retrieval evaluation'.")
    questions = load_questions(args.questions)
    if args.verified_only:
        questions = [q for q in questions if q["verified"]]
        if not questions:
            raise SystemExit("No verified questions yet. Set \"verified\": true after checking a page.")
    unverified = sum(not q["verified"] for q in questions)

    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    pdf_bytes = args.pdf.read_bytes()
    k = config.TOP_K

    print(f"\nRetrieval evaluation: {len(questions)} questions, top-{k} chunks, {args.pdf.name}")
    if unverified:
        print(f"PROVISIONAL: {unverified} of {len(questions)} questions have expected pages that a "
              "person has not verified yet. Don't quote these numbers as final.")
    print(f"\n{'Chunk size':>10} {'Overlap':>8} {'Chunks':>7} {'Index time':>11} "
          f"{'Hit@1':>12} {'Hit@' + str(k):>12}")

    all_results = {}
    for chunk_size in args.chunk_sizes:
        overlap = chunk_size // 10  # 10% overlap for every size, so the comparison is fair.
        started = time.perf_counter()
        vectorstore = build_index(pdf_bytes, embeddings, chunk_size, overlap)
        index_seconds = time.perf_counter() - started
        results = evaluate(vectorstore, questions, k)
        all_results[chunk_size] = results
        hits_1 = sum(r["hit_at_1"] for r in results)
        hits_k = sum(r[f"hit_at_{k}"] for r in results)
        print(f"{chunk_size:>10} {overlap:>8} {vectorstore.index.ntotal:>7} {index_seconds:>10.1f}s "
              f"{hits_1:>3}/{len(results)} {hit_rate(results, 'hit_at_1'):>6.0%} "
              f"{hits_k:>3}/{len(results)} {hit_rate(results, f'hit_at_{k}'):>6.0%}")

    if args.details:
        for chunk_size, results in all_results.items():
            print(f"\nPer-question results, chunk size {chunk_size}:")
            for r in results:
                mark = "HIT " if r[f"hit_at_{k}"] else "MISS"
                print(f"  {mark} {r['id']:>3}  expected {r['expected_pages']}  "
                      f"retrieved {r['retrieved_pages']}  {r['question']}")


if __name__ == "__main__":
    main()
