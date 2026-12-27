
import time

from google import genai
from google.genai import types

from app.config import LLM_API_KEY

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768
EMBEDDING_ITEMS_PER_MINUTE = 80

_client = None
_embedding_window_started = time.monotonic()
_embedding_items_in_window = 0


def _wait_for_embedding_quota(item_count):
    global _embedding_window_started, _embedding_items_in_window

    now = time.monotonic()
    elapsed = now - _embedding_window_started
    if elapsed >= 60:
        _embedding_window_started = now
        _embedding_items_in_window = 0
        elapsed = 0

    if _embedding_items_in_window + item_count > EMBEDDING_ITEMS_PER_MINUTE:
        time.sleep(max(0, 60 - elapsed))
        _embedding_window_started = time.monotonic()
        _embedding_items_in_window = 0

    _embedding_items_in_window += item_count


def get_embedding_client():
    global _client

    if _client is None:
        if not LLM_API_KEY:
            raise ValueError("LLM_API_KEY is not configured.")

        _client = genai.Client(api_key=LLM_API_KEY)

    return _client


def get_embedding(text):
    client = get_embedding_client()
    _wait_for_embedding_quota(1)

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIMENSION,
        ),
    )

    return response.embeddings[0].values


def get_embeddings(texts):
    client = get_embedding_client()
    all_embeddings = []

    # Keep requests well below the provider's per-minute request quota.
    batch_size = 20

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

        _wait_for_embedding_quota(len(batch))
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=EMBEDDING_DIMENSION,
            ),
        )

        all_embeddings.extend(
            embedding.values for embedding in response.embeddings
        )

    return all_embeddings
