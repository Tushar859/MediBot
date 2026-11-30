"""Quick live check of your Groq API key: lists the models it can use and sends one tiny request.

Run:  python check_groq_model.py
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

from groq import Groq

import config

SECRETS_FILE = Path(__file__).parent / ".streamlit" / "secrets.toml"


def read_api_key() -> str:
    """Read GROQ_API_KEY the same way the app does: Streamlit secrets first, then the environment."""
    key = ""
    if SECRETS_FILE.is_file():
        try:
            key = tomllib.loads(SECRETS_FILE.read_text(encoding="utf-8")).get("GROQ_API_KEY", "")
        except tomllib.TOMLDecodeError:
            print(f"Warning: {SECRETS_FILE} is not valid TOML; falling back to the environment.")
    if not isinstance(key, str):
        key = ""
    return (key or os.getenv("GROQ_API_KEY", "")).strip()


def main() -> None:
    api_key = read_api_key()
    if not api_key:
        print("Error: set GROQ_API_KEY in .streamlit/secrets.toml or as an environment variable.")
        return

    try:
        client = Groq(api_key=api_key)
        available = sorted(model.id for model in client.models.list().data)
        print("Models this key can use:")
        for model_id in available:
            marker = "  <- configured in config.py" if model_id == config.GROQ_MODEL else ""
            print(f"  {model_id}{marker}")
        if config.GROQ_MODEL not in available:
            print(f"\nError: {config.GROQ_MODEL} is not available. Pick another model in config.py.")
            return

        reply = client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=[{"role": "user", "content": "Reply with exactly: OK"}],
            max_tokens=200,
            temperature=0,
        )
        print(f"\nTest reply from {config.GROQ_MODEL}: {reply.choices[0].message.content}")
    except Exception as exc:
        # Never let an error message accidentally print the key.
        safe_error = re.sub(r"gsk_\w+", "[redacted]", str(exc).replace(api_key, "[redacted]"))
        print(f"Error: {safe_error}")


if __name__ == "__main__":
    main()
