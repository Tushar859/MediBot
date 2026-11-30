# 🩺 MediBot — Medical Document Assistant

[![Tests](https://github.com/Tushar859/MediBot/actions/workflows/tests.yml/badge.svg)](https://github.com/Tushar859/MediBot/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)
![LangChain](https://img.shields.io/badge/RAG-LangChain%20LCEL-1c3c3c)

**▶ Live demo: [medibot-rag-assistant.streamlit.app](https://medibot-rag-assistant.streamlit.app)** (free hosting, so the first load can take a minute while the app wakes up)

**Ask questions about a medical PDF and get answers grounded in that document, with page citations.**
MediBot is a Retrieval-Augmented Generation (RAG) app: it searches the uploaded PDF for the most relevant passages and answers only from them, using a free Groq-hosted LLM.

> ⚠️ **Not medical advice.** MediBot is an educational document-assistance tool. It does not diagnose or recommend treatment. Always consult a qualified healthcare professional.

![MediBot answering a follow-up question with cited source pages](docs/screenshots/chat.png)

## Why

Medical guides are long, and searching them by keyword misses answers phrased differently. A general chatbot can answer fluently but may invent facts and can't show where an answer came from. MediBot answers **only from the document you upload**, shows the exact passages and pages it used, and says so when the document doesn't contain the answer.

## Features

| | |
|---|---|
| **Grounded answers** | Retrieves the 3 most relevant passages and tells the model to answer only from them; replies "I couldn't find this in the uploaded document" otherwise |
| **Page citations** | Answers cite passages as [1]–[3]; each source card shows the PDF page and the full passage. Citation numbers that match no retrieved passage are flagged |
| **Follow-up questions** | "What are its symptoms?" is rewritten to "What are the symptoms of asthma?" using recent chat history before searching; the rewritten search is shown |
| **Streaming** | Answers appear word by word |
| **Scanned PDFs** | Pages with no text layer are read with Tesseract OCR |
| **Persistent index cache** | Each FAISS index is saved under a SHA-256 hash of the PDF, so re-uploading the same file (renamed or after a restart) skips re-embedding |
| **Large PDFs** | Choose the first 50 pages, a page range, or the whole document |
| **Measured retrieval** | A Hit@1 / Hit@3 evaluation over 20 questions compares chunk sizes, without any LLM calls |
| **Tested** | 44 pytest tests with fake LLM, embeddings and OCR; GitHub Actions runs them on every push |

## Screenshots

| Welcome | Document ready |
|---|---|
| ![Welcome screen](docs/screenshots/welcome.png) | ![PDF loaded from the saved index](docs/screenshots/ready.png) |

## How it works

```mermaid
flowchart LR
    A[PDF upload] --> B[Text per page<br/>OCR for blank pages]
    B --> H{Saved index for<br/>this PDF hash?}
    H -- yes --> F[(FAISS index)]
    H -- no --> C[Chunks<br/>500 chars, 50 overlap]
    C --> D[Embeddings<br/>all-MiniLM-L6-v2]
    D --> F
    F -. saved to disk .-> H
    Q[Question] --> R{Chat history?}
    R -- yes --> W[Rewrite into a<br/>standalone question]
    R -- no --> S
    W --> S[Retrieve top 3 chunks]
    F --> S
    S --> P[Prompt with numbered<br/>sources 1-3]
    P --> L[Groq LLM<br/>gpt-oss-20b]
    L --> O[Streamed answer<br/>+ source cards]
```

The answering step is a LangChain **LCEL** chain, `prompt | llm | StrOutputParser()`. Retrieval runs as a separate first step so the same passages can be shown as sources.

**Chat history vs. document context:** the chat history is used only to rewrite follow-up questions. The answer step sees only the retrieved PDF passages, so earlier answers can't be repeated as facts.

**Two caches:** `st.session_state` keeps the current index in memory for one browser tab. The disk cache (`faiss_index/<hash>_<pages>_<chunks>/`) keeps indexes across uploads and restarts. A saved index is reused only if its `info.json` (written last) exists and records the same embedding model and chunk settings; a damaged index is rebuilt automatically.

> 🔒 **Security note:** FAISS stores chunk texts in a Python pickle file (`index.pkl`), and loading a pickle can run code. MediBot loads only index folders it wrote itself, under names derived from a hash it computed. Never copy index files from an untrusted source into `faiss_index/`.

## Tech stack

| Layer | Tools |
|---|---|
| UI | Streamlit (theme in `.streamlit/config.toml`) |
| RAG pipeline | LangChain, LCEL, PyPDFLoader, RecursiveCharacterTextSplitter |
| Embeddings and search | Sentence Transformers `all-MiniLM-L6-v2`, FAISS |
| LLM | Groq API via `langchain-groq`, model `openai/gpt-oss-20b` (free tier) |
| OCR | Tesseract, pypdfium2 |
| Testing and CI | pytest, Streamlit AppTest, GitHub Actions |

> **Why not Llama?** Groq retired its Llama chat models for free and developer accounts in August 2026 and recommends `openai/gpt-oss-20b` as the replacement. The model name lives in `config.py`; `python check_groq_model.py` lists what your key can use.

## Project structure

```text
.
├── app.py                 # Streamlit page: sidebar, upload flow, chat, error messages
├── rag.py                 # PDF reading + OCR, chunking, FAISS, rewrite and answer chains, citations
├── index_cache.py         # PDF hashing; saving and loading FAISS indexes on disk
├── ui.py                  # Welcome screen and source cards
├── config.py              # Every setting in one place (model, chunk size, top-k, limits)
├── check_groq_model.py    # Lists the models your Groq key can use and sends one test request
├── evaluation/            # Hit@k retrieval evaluation and its 20-question dataset
├── tests/                 # 44 pytest tests (no API calls, no model downloads)
├── docs/screenshots/      # README images
├── data/                  # Sample PDF for the evaluation (git-ignored)
├── requirements.txt       # App dependencies (CPU-only PyTorch)
├── requirements-dev.txt   # App dependencies + pytest
├── packages.txt           # System packages for Streamlit Cloud (Tesseract)
└── .streamlit/
    ├── config.toml            # Theme and server settings
    └── secrets.toml.example   # Template for your GROQ_API_KEY
```

## Run locally

Python 3.11 or 3.12. In PowerShell, from the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

**Add a free Groq API key.** Create one at <https://console.groq.com/keys> (no paid plan needed), then copy the template and paste the key in:

```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

```toml
GROQ_API_KEY = "gsk_your_key_here"
```

A `GROQ_API_KEY` environment variable also works. `secrets.toml` is git-ignored; never commit it or show it in a screenshot.

**Start the app:**

```powershell
streamlit run app.py
```

It opens at `http://localhost:8501`. `.streamlit/config.toml` turns off Streamlit's file watcher, which otherwise prints harmless `torchvision` tracebacks from the `transformers` library. While editing code, turn auto-reload back on:

```powershell
streamlit run app.py --server.fileWatcherType auto
```

**Optional checks:**

```powershell
python check_groq_model.py
```

**OCR (scanned PDFs only):** install Tesseract, for example `winget install UB-Mannheim.TesseractOCR`. MediBot finds it on `PATH`, in `C:\Program Files\Tesseract-OCR`, or at the path in a `TESSERACT_CMD` environment variable.

## Tests

```powershell
python -m pytest
```

The 44 tests swap the Groq model, the embedding model and Tesseract for small fakes, so they run offline in seconds and use none of your API quota. They cover PDF validation, page ranges, page metadata, chunking, the OCR fallback, the disk cache (including corrupted and unfinished saves), citations, follow-up rewriting, API-key handling, error messages and the Hit@k logic. Two deliberately injected bugs (OCR on every page, an off-by-one page range) were each caught by a test.

GitHub Actions (`.github/workflows/tests.yml`) runs the same suite on every push and pull request.

## Retrieval evaluation

Answers can only be as good as the retrieved passages, so retrieval is measured on its own, with no LLM calls.

**Sample document:** *Your Guide to Lowering Your Blood Pressure With DASH* (NHLBI, NIH Publication No. 06-4082, revised 2006, 64 pages). NHLBI states that most information on its website is in the public domain, asking that publications not be changed or used for endorsement. The PDF is not stored in this repository:

```powershell
Invoke-WebRequest https://www.nhlbi.nih.gov/files/docs/public/heart/new_dash.pdf -OutFile data\new_dash.pdf -UseBasicParsing
```

**Metric:** for each of the 20 questions in `evaluation/questions.json`, the top 3 chunks are retrieved. It's a **hit** if at least one comes from a page that contains the answer. **Hit@3 = hits ÷ questions.** Hit@1 counts only the first chunk. Pages are PDF page numbers (1 = cover), the same numbers MediBot cites.

```powershell
python -m evaluation.evaluate_retrieval --details
```

**Results (provisional):** the expected pages haven't all been checked by hand yet, so these numbers may change.

| Chunk size (10% overlap) | Chunks | Hit@1 | Hit@3 |
|---|---|---|---|
| 300 | 269 | 65% | 75% |
| **500 (current)** | 166 | 55% | 70% |
| 800 | 120 | 60% | 90% |

**Limitations:** a hit means the right *page* was retrieved, not that the final answer is correct. A fact may appear on pages missing from the labels. With 20 questions, one question moves the score by 5 points. Results come from a single booklet.

## Deploy to Streamlit Community Cloud (free)

1. Push the repository to GitHub.
2. At <https://share.streamlit.io>, create an app from the repository, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python **3.12** (the version this project was tested with).
4. In **Secrets**, add `GROQ_API_KEY = "gsk_..."`.
5. Deploy, then try a small text-based PDF first.

`requirements.txt` installs **CPU-only PyTorch** through a `--find-links` line. Without it, a Linux install resolves to GPU PyTorch plus 15 `nvidia-*` packages that the app never uses. A plain `--extra-index-url` was avoided on purpose: Streamlit Cloud installs with `uv`, which would then pull older copies of packages like `requests`, `urllib3` and `certifi` from the PyTorch index. `packages.txt` installs Tesseract for OCR.

**Things to know about the free hosting:**
- The disk is temporary, so saved indexes are lost when the app restarts or redeploys. The app still works; it rebuilds the index on the next upload.
- Free apps have limited memory. The live demo handled the 64-page DASH booklet (first 50 pages, 137 passages) without problems; much larger PDFs may need a page range.
- Free apps go to sleep after a period without visitors; the next visitor wakes them up, which takes a minute.
- Groq's free tier has rate limits. When one is reached, the app asks the user to wait a minute; each visitor session is also limited to 10 questions.

## Limitations

- Answers use only the 3 retrieved passages, so information elsewhere in the document can be missed.
- Follow-up rewriting costs one extra API call and can occasionally misread an unusual phrasing; the rewritten search is shown so it's easy to spot.
- The model sometimes writes citations as 【1】 instead of [1]; both are checked against the retrieved sources.
- OCR is slower than text extraction and may misread low-quality scans.
- Extracted PDF text is saved on the server in `faiss_index/`, which is never cleaned automatically. Don't upload personal medical records to a public deployment.
- Evaluation covers retrieval only, on one document, with labels still being verified.

## Future improvements

- Show the cited PDF page next to the chat, with the passage highlighted.
- Hybrid search (keywords + embeddings) and a re-ranking step, measured with the existing Hit@k script.
- Evaluate answer quality as well as retrieval (e.g. checking answers against the cited passages).
- Clean up old cache folders automatically.
- A FastAPI backend so other front ends could use the same RAG pipeline.

## License

No license has been chosen yet.
