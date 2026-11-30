# MediBot — Medical Knowledge Assistant

MediBot is a simple **Retrieval-Augmented Generation (RAG)** chatbot for asking questions about a PDF. Upload a trusted medical reference, ask a question, and get an answer based on relevant passages from that document, with source page numbers.

> **Note:** MediBot is an educational demo. It does not provide medical diagnosis or treatment advice. Always consult a qualified healthcare professional for personal medical concerns.

## Features

- Upload a PDF and ask questions about its contents.
- Extract text from regular PDFs and use Tesseract OCR for scanned pages.
- Search the document with Sentence Transformers embeddings and a FAISS vector index.
- Retrieve the three most relevant passages for each question.
- Generate a concise answer using the retrieved passages and a Hugging Face hosted Qwen model.
- Show source pages, provide example questions, and keep chat history during the current Streamlit session.
- Choose a quick-start page range, custom range, or the full document for PDFs longer than 50 pages.
- Limit each browser session to 10 questions as a lightweight demo safeguard.

## How it works

```text
Upload PDF
   ↓
Extract text (OCR for scanned pages)
   ↓
Split text into overlapping chunks
   ↓
Create embeddings and store them in FAISS
   ↓
Retrieve the 3 most relevant chunks for a question
   ↓
Ask the language model to answer from those passages
   ↓
Show the answer and source pages
```

The PDF and FAISS index are held in the running app's session while the user works with the document. They are not saved as a permanent document library by MediBot. The Hugging Face token belongs to the app owner; visitors do not need their own token.

## Technology

- **Python** — application and RAG logic
- **Streamlit** — web interface and session state
- **LangChain** (`langchain-community`, `langchain-huggingface`) — PDF loading, text splitting, prompts, embeddings, and vector store integration
- **PyPDF** — PDF text extraction
- **Tesseract OCR + PyPDFium2** — text extraction from scanned pages
- **Sentence Transformers** (`all-MiniLM-L6-v2`) — text embeddings
- **FAISS** — similarity search over document chunks
- **Hugging Face Inference Providers** — hosted model API
- **Qwen** (`Qwen/Qwen2.5-7B-Instruct`) — answer generation, routed through the Featherless AI provider

## Project structure

```text
.
├── app.py             # Streamlit page, upload flow, session state, and chat
├── rag.py             # PDF processing, OCR, FAISS indexing, retrieval, and answers
├── ui.py              # Styling, sample questions, source display, and page helpers
├── requirements.txt   # Python dependencies
├── packages.txt       # System packages for Streamlit Community Cloud (Tesseract)
├── check_hf_model.py  # Small live check for the configured model and provider
└── .streamlit/
    └── secrets.toml.example  # Template for the local HF_TOKEN secret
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

### Configure the Hugging Face token

The app owner must provide a Hugging Face user token with **Make calls to Inference Providers** permission. The app currently routes Qwen through Featherless AI using Hugging Face's router. Provider access and credits are controlled by Hugging Face and the provider; the hosted API is not guaranteed to be free.

For local development, copy the template and put your token in it:

```powershell
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

```toml
HF_TOKEN = "hf_your_token_here"
```

Alternatively, set an `HF_TOKEN` environment variable before starting Streamlit.

For Streamlit Community Cloud, add `HF_TOKEN` under the app's **Settings → Secrets**. Never commit `secrets.toml`, paste the token into source code, or publish it in a screenshot. The repository's `.gitignore` excludes the local secrets file.

### Check the model connection

With the token configured, run this optional live request:

```powershell
python check_hf_model.py
```

It reads the token from `.streamlit/secrets.toml` (or the `HF_TOKEN` environment variable), sends a short prompt to the configured model/provider, and prints the response or a sanitized error. It does not process a PDF or rebuild the FAISS index.

## OCR setup

OCR is needed only for scanned/image-only pages. Streamlit Community Cloud installs Tesseract using `packages.txt`. On Windows, install the Tesseract OCR application separately (for example `winget install UB-Mannheim.TesseractOCR`) and make sure `tesseract.exe` is on `PATH`; MediBot also checks the default `C:\Program Files\Tesseract-OCR` folder. If it is installed in a custom location, set `TESSERACT_CMD` to its full path before launching Streamlit.

## Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
3. Add `HF_TOKEN` in the app's private **Settings → Secrets**.
4. Deploy and try the app with a small, text-based PDF first.

`requirements.txt` installs the Python packages, while `packages.txt` installs Tesseract for OCR. Hosted model inference still depends on the Hugging Face account's provider availability, credits, and billing status.

## Limitations

- Answers are based on the three passages retrieved from the uploaded PDF. The model may miss information elsewhere in the document.
- Image-only PDFs need OCR, which can take time and may not read low-quality scans accurately.
- Large PDFs take longer to prepare. For documents over 50 pages, start with a smaller page range when possible.
- The 10-question limit applies to each Streamlit session; it is not a shared, account-wide quota.
- Uploaded PDFs are processed by the app server for the current session. Do not upload sensitive personal or medical records to a public demo.
- Hosted model access can fail when a provider does not support the selected model or when account credits are exhausted.

## License

Add a `LICENSE` file before redistributing this project. Until then, no license is specified.
