"""Tests for app.py: API-key handling and error messages. No real API calls are made."""

from pathlib import Path

import groq
import httpx
from streamlit.testing.v1 import AppTest

from app import friendly_error_message

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


def make_groq_error(error_class, status_code: int):
    """Build a Groq SDK error the same way the SDK does when an HTTP request fails."""
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status_code, request=request)
    return error_class("error", response=response, body=None)


def test_missing_api_key_shows_setup_message(tmp_path, monkeypatch):
    # Run from an empty folder so the real .streamlit/secrets.toml is not found.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    app = AppTest.from_file(APP_FILE, default_timeout=60).run()

    assert not app.exception
    assert "GROQ_API_KEY" in app.error[0].value
    assert len(app.get("file_uploader")) == 0  # No upload box until the app is configured.


def test_api_key_from_environment_is_accepted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_fake_key_for_tests")

    app = AppTest.from_file(APP_FILE, default_timeout=60).run()

    assert not app.exception
    assert len(app.error) == 0
    assert len(app.get("file_uploader")) == 1


def test_friendly_error_message_explains_common_groq_failures():
    rejected_key = friendly_error_message(make_groq_error(groq.AuthenticationError, 401))
    rate_limited = friendly_error_message(make_groq_error(groq.RateLimitError, 429))
    unknown = friendly_error_message(RuntimeError("boom"))

    assert "GROQ_API_KEY" in rejected_key
    assert "limit" in rate_limited
    assert "try again" in unknown
