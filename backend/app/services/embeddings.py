
from google import genai
from google.genai import types

from app.config import LLM_API_KEY

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSION = 768

_client = None


def get_embedding_client():
    global _client

    if _client is None:
        if not LLM_API_KEY:
            raise ValueError("LLM_API_KEY is not configured.")

        _client = genai.Client(api_key=LLM_API_KEY)

    return _client


def get_embedding(text):
    client = get_embedding_client()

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

    # Process small batches to avoid large memory usage.
    batch_size = 5

    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]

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
