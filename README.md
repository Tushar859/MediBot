# MediBot — Medical Knowledge Assistant

MediBot is a simple **Retrieval-Augmented Generation (RAG)** chatbot for asking questions about a PDF. Upload a trusted medical reference, ask a question, and get an answer based on relevant passages from that document, with source page numbers.

> **Note:** MediBot is an educational demo. It does not provide medical diagnosis or treatment advice. Always consult a qualified healthcare professional for personal medical concerns.

## Features

- Upload a PDF and ask questions about its contents.
- Extract text from regular PDFs and use Tesseract OCR for scanned pages.
- Search the document with Sentence Transformers embeddings and a FAISS vector index.
- Retrieve the three most relevant passages for each question.
- Generate a concise answer with a Groq-hosted open-weight model (`openai/gpt-oss-20b`, free tier), built as a LangChain LCEL chain.
- Stream the answer word by word and cite retrieved passages as [1], [2], [3]; citations that don't match a retrieved source are flagged under the answer.
- Say "I couldn't find this in the uploaded document" when the retrieved passages don't contain the answer.
- Show source pages, provide example questions, and keep chat history during the current Streamlit session.
- Choose a quick-start page range, custom range, or the full document for PDFs longer than 50 pages.
- Save each FAISS index to disk, keyed by a SHA-256 hash of the PDF, so re-uploading the same PDF (even under another name, or after a restart) loads the saved index instead of embedding it again.
- Understand follow-up questions: "What are its symptoms?" after "How is asthma treated?" is rewritten to "What are the symptoms of asthma?" before searching, and the app shows the rewritten search. The first question of a chat is searched as-is, with no extra API call.
- Limit each browser session to 10 questions as a lightweight demo safeguard.

## How it works

```text
Upload PDF
   ↓
Extract text (OCR for scanned pages)
   ↓
Split text into overlapping chunks
   ↓
Saved index for this PDF hash? → load it from faiss_index/ (skip the next step)
   ↓
Create embeddings, store them in FAISS, save the index to disk
   ↓
Follow-up question? → rewrite it into a standalone question using the last 3 chat turns
   ↓
Retrieve the 3 most relevant chunks for the (rewritten) question
   ↓
Number them [1]–[3] and fill the prompt (LCEL: prompt | llm | parser)
   ↓
Stream the Groq model's answer
   ↓
Show the answer, citation check, and source pages
```

There are two caches. **Session state** keeps the current index in memory for one browser tab, so follow-up questions don't touch the disk. The **disk cache** (`faiss_index/`, one folder per PDF hash + page range + chunk settings) keeps indexes between uploads and restarts. A folder is reused only if its `info.json` exists (written last, so an interrupted save is ignored) and records the same embedding model and chunk settings; a damaged index is rebuilt automatically.

> **Security note:** FAISS stores chunk texts in a Python pickle file (`index.pkl`), and loading a pickle can execute code. MediBot only loads index folders that it wrote itself, under names derived from a hash it computed. Never copy index files from an untrusted source into `faiss_index/`. The Groq API key belongs to the app owner; visitors do not need their own key.

## Technology

- **Python** — application and RAG logic
- **Streamlit** — web interface and session state
- **LangChain** (`langchain-community`, `langchain-huggingface`) — PDF loading, text splitting, prompts, embeddings, and vector store integration
- **PyPDF** — PDF text extraction
- **Tesseract OCR + PyPDFium2** — text extraction from scanned pages
- **Sentence Transformers** (`all-MiniLM-L6-v2`) — text embeddings
- **FAISS** — similarity search over document chunks
- **Groq API** (`langchain-groq`) — fast hosted inference on the free tier
- **GPT-OSS-20B** (`openai/gpt-oss-20b`) — open-weight answer model. Groq retired its Llama chat models for free accounts in August 2026; this is Groq's recommended replacement
- **Pytest** — unit tests that mock the LLM, so they never call the API

## Project structure

```text
.
├── config.py          # All settings: model name, chunk size, top-k, limits
├── app.py             # Streamlit page, upload flow, session state, and chat
├── index_cache.py     # PDF hashing and saving/loading FAISS indexes on disk
├── rag.py             # PDF processing, OCR, FAISS indexing, retrieval, and answers
├── ui.py              # Styling, sample questions, source display, and page helpers
├── requirements.txt   # Python dependencies
├── packages.txt       # System packages for Streamlit Community Cloud (Tesseract)
├── check_groq_model.py  # Lists the models your key can use and sends one test request
├── evaluation/        # Hit@k retrieval evaluation script and 20-question dataset
├── data/              # Sample PDF goes here (git-ignored, see Retrieval evaluation)
├── tests/             # Pytest tests (no real API calls)
└── .streamlit/
    └── secrets.toml.example  # Template for the local GROQ_API_KEY secret
```

## Run locally

Use Python 3.11 or newer. In PowerShell, open the project folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

The look (dark theme, teal accent, Inter font) is set in `.streamlit/config.toml` using Streamlit's built-in theme options. That file also turns off Streamlit's file watcher, which otherwise prints harmless `torchvision` tracebacks from the `transformers` library. While editing code, turn auto-reload back on:

```powershell
streamlit run app.py --server.fileWatcherType auto
```

### Configure the Groq API key (free)

1. Create a free key at <https://console.groq.com/keys>. No paid plan is needed; the free tier has rate limits.
2. Copy the template and paste your key into it:

```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

```toml
GROQ_API_KEY = "gsk_your_key_here"
```

Alternatively, set a `GROQ_API_KEY` environment variable before starting Streamlit. Never commit `secrets.toml`, paste the key into source code, or show it in a screenshot; `.gitignore` already excludes the file.

### Check the model connection

```powershell
python check_groq_model.py
```

It lists the models your key can use, marks the one configured in `config.py`, and sends one tiny test request.

### Run the tests

```powershell
python -m pytest
```

The 41 tests replace the Groq model, the embedding model and Tesseract with small fakes, so they run offline in seconds and use none of your free quota. They cover PDF checks, page ranges, chunking, the OCR fallback, the disk cache, citations, follow-up rewriting, API-key handling and the Hit@k logic.

GitHub Actions (`.github/workflows/tests.yml`) runs the same tests on every push and pull request, installing CPU-only PyTorch to keep the setup small.

## Retrieval evaluation

MediBot's answers can only be as good as the passages it retrieves, so retrieval is measured separately, without any LLM calls (no API key or quota needed).

**Sample document:** *Your Guide to Lowering Your Blood Pressure With DASH* (NHLBI, NIH Publication No. 06-4082, revised 2006, 64 pages). NHLBI states that most information on its website is in the public domain, asking that publications not be changed or used for endorsement. The PDF is **not** stored in this repository; download it into `data/`:

```powershell
Invoke-WebRequest https://www.nhlbi.nih.gov/files/docs/public/heart/new_dash.pdf -OutFile data\new_dash.pdf -UseBasicParsing
```

**Dataset:** `evaluation/questions.json` has 20 questions with the PDF page(s) that contain each answer. Page numbers are PDF pages (1 = cover), the same numbers MediBot cites; they are not the booklet's printed page numbers. Each question has `"verified": false` until a person has checked its expected pages in the PDF.

**Metric:** for each question, the top 3 chunks are retrieved. It is a **hit** if at least one of them comes from an expected page. **Hit@3 = hits ÷ questions.** Hit@1 (only the first chunk counts) is also reported.

```powershell
python -m evaluation.evaluate_retrieval --details
```

```powershell
python -m evaluation.evaluate_retrieval --verified-only
```

The script builds a fresh index for chunk sizes 300, 500 and 800 characters (each with 10% overlap) and prints Hit@1 and Hit@3 for each. While any question is unverified, the output is labelled **PROVISIONAL**.

**Limitations of page-based evaluation:**
- A hit means the right *page* was retrieved, not that the retrieved chunk contains the answer, or that the final LLM answer is correct.
- Some facts appear on several pages; any page missing from `expected_pages` turns a correct retrieval into a "miss".
- With 20 questions, one question changes the score by 5 percentage points, so small differences between chunk sizes may be noise.
- The questions come from one booklet, so results may not carry over to other documents.

## OCR setup

OCR is needed only for scanned/image-only pages. Streamlit Community Cloud installs Tesseract using `packages.txt`. On Windows, install the Tesseract OCR application separately (for example `winget install UB-Mannheim.TesseractOCR`) and make sure `tesseract.exe` is on `PATH`; MediBot also checks the default `C:\Program Files\Tesseract-OCR` folder. If it is installed in a custom location, set `TESSERACT_CMD` to its full path before launching Streamlit.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
3. Add `GROQ_API_KEY` in the app's private **Settings → Secrets**.
4. Deploy and try the app with a small, text-based PDF first.

`requirements.txt` installs the Python packages, while `packages.txt` installs Tesseract for OCR. Answers depend on Groq's free-tier rate limits; when a limit is reached the app asks the user to wait a minute.

## Limitations

- Follow-up rewriting uses one extra API call and depends on the model understanding the conversation; an unusual phrasing can be rewritten imperfectly. The rewritten search is shown above each answer so the user can see what was searched. Only the last 3 question/answer pairs are considered.
- Answers are based on the three passages retrieved from the uploaded PDF. The model may miss information elsewhere in the document.
- Image-only PDFs need OCR, which can take time and may not read low-quality scans accurately.
- Large PDFs take longer to prepare. For documents over 50 pages, start with a smaller page range when possible.
- The 10-question limit applies to each Streamlit session; it is not a shared, account-wide quota.
- The extracted text of uploaded PDFs is saved on the server in `faiss_index/`. Do not upload sensitive personal or medical records to a public demo.
- The disk cache is never cleaned up automatically; delete `faiss_index/` to free space. On Streamlit Community Cloud the disk is temporary, so saved indexes disappear when the app restarts or redeploys. The app still works; it just rebuilds the index.
- A cache hit skips embedding the PDF, but a freshly started server still loads the embedding model once, because each question also has to be embedded.
- Groq's free tier has rate limits, and Groq can retire models. The model name lives in `config.py`, and `check_groq_model.py` shows which models are currently available.

## License

Add a `LICENSE` file before redistributing this project. Until then, no license is specified.
