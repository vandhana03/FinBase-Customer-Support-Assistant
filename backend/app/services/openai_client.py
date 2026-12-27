"""Shared OpenAI client configured from backend environment settings."""

from functools import lru_cache

from openai import OpenAI

from app.config import OPENAI_API_KEY, OPENAI_TIMEOUT_SECONDS


@lru_cache(maxsize=1)
def get_openai_client():
    """Return a cached OpenAI client, requiring an explicit API key."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add your OpenAI API key to backend/.env."
        )
    return OpenAI(api_key=OPENAI_API_KEY, timeout=OPENAI_TIMEOUT_SECONDS)
