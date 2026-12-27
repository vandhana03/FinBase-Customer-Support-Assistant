"""Shared OpenAI client configured from backend environment settings."""

from openai import OpenAI

from app.config import OPENAI_API_KEY, OPENAI_TIMEOUT_SECONDS

_client = None


def get_openai_client():
    """Return a cached OpenAI client, requiring an explicit API key."""
    global _client
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add your OpenAI API key to backend/.env."
        )
    if _client is None:
        _client = OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=OPENAI_TIMEOUT_SECONDS,
        )
    return _client
