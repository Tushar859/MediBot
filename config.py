"""All MediBot settings in one place, so changing a model or a number means editing one file."""

# --- Language model (Groq free tier) ---
# Groq retired its Llama chat models for free accounts in August 2026; GPT-OSS-20B is the
# replacement Groq recommends. Run `python check_groq_model.py` to see what your key can use.
GROQ_MODEL = "openai/gpt-oss-20b"
TEMPERATURE = 0.1  # Low temperature = more factual, less creative answers.
MAX_ANSWER_TOKENS = 1024  # Upper limit on answer length (includes the model's hidden reasoning).
REASONING_EFFORT = "low"  # GPT-OSS "thinks" before answering; "low" keeps answers fast and cheap.

# --- Document search (retrieval) ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500  # Characters per chunk.
CHUNK_OVERLAP = 50  # Characters shared between neighbouring chunks.
TOP_K = 3  # Number of chunks retrieved for each question.

# --- Follow-up questions ---
HISTORY_TURNS = 3  # How many recent question/answer pairs the rewriter sees.
HISTORY_ANSWER_CHARS = 400  # Long answers are cut to this length before being sent to the rewriter.

# --- Saved indexes (disk cache) ---
INDEX_CACHE_DIR = "faiss_index"  # One sub-folder per PDF + page range + chunk settings. Git-ignored.

# --- App limits ---
QUESTION_LIMIT = 10  # Questions per browser session, to protect the free API quota.
LARGE_PDF_PAGES = 50  # PDFs longer than this get the page-range options.
