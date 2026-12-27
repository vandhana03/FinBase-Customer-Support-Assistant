"""Local document and query embeddings using ChromaDB's ONNX MiniLM model."""

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

_embedding_function = None


def get_embedding_function():
    """Return the cached local ONNX embedding function."""
    global _embedding_function
    if _embedding_function is None:
        _embedding_function = DefaultEmbeddingFunction()
    return _embedding_function


def get_embedding(text):
    """Create a query embedding with the local MiniLM model."""
    return get_embedding_function()([text])[0]


def get_embeddings(texts):
    """Create document embeddings with the local MiniLM model."""
    if not texts:
        return []
    return get_embedding_function()(texts)
