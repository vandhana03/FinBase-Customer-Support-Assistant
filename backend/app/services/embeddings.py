"""OpenAI document and query embeddings for the ChromaDB vector store."""

from functools import lru_cache

from app.config import EMBEDDING_MODEL_NAME
from app.services.openai_client import get_openai_client


@lru_cache(maxsize=256)
def get_embedding(text):
    """Create a query embedding with the configured OpenAI embedding model."""
    return get_embeddings([text])[0]


def get_embeddings(texts):
    """Create document embeddings with the configured OpenAI embedding model."""
    if not texts:
        return []
    response = get_openai_client().embeddings.create(
        model=EMBEDDING_MODEL_NAME,
        input=texts,
    )
    return [
        item.embedding
        for item in sorted(response.data, key=lambda embedding: embedding.index)
    ]
