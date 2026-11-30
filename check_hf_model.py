"""Minimal live check for MediBot's configured Hugging Face model/provider."""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

from huggingface_hub import InferenceClient


MODEL = "Qwen/Qwen2.5-7B-Instruct"
SECRETS_FILE = Path(__file__).parent / ".streamlit" / "secrets.toml"


def read_token() -> str:
    """Read HF_TOKEN the same way the app does: Streamlit secrets first, then the environment."""
    token = ""
    if SECRETS_FILE.is_file():
        try:
            token = tomllib.loads(SECRETS_FILE.read_text(encoding="utf-8")).get("HF_TOKEN", "")
        except tomllib.TOMLDecodeError:
            print(f"Warning: {SECRETS_FILE} is not valid TOML; falling back to the environment.")
    if not isinstance(token, str):
        token = ""
    return (token or os.getenv("HF_TOKEN", "")).strip()


def main() -> None:
    """Send one tiny request and print only its answer or a sanitized error."""
    token = read_token()
    if not token:
        print("Error: set HF_TOKEN in .streamlit/secrets.toml or as an environment variable.")
        return

    try:
        # With an hf_ token, huggingface_hub routes Featherless requests through HF.
        client = InferenceClient(provider="featherless-ai", token=token)
        result = client.chat_completion(
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            model=MODEL,
            max_tokens=10,
            temperature=0,
        )
        print(result.choices[0].message.content or "")
    except Exception as exc:
        # Never let an exception accidentally reveal a token in terminal output.
        safe_error = str(exc).replace(token, "[redacted]")
        safe_error = re.sub(r"hf_[A-Za-z0-9]{10,}", "[redacted]", safe_error)
        print(f"Error: {safe_error}")


if __name__ == "__main__":
    main()
