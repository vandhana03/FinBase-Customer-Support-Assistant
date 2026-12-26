"""
embeddings.py - Step 4 of the RAG pipeline.

Converts text chunks and customer questions into numerical vectors
using the free, lightweight Sentence Transformers model: all-MiniLM-L6-v2.

The model is loaded only ONCE and reused for all requests.
"""

from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL_NAME

# Global variable so the model loads only once in memory
_embedding_model = None


def get_embedding_model():
    """Load the SentenceTransformer model once and return it."""
    global _embedding_model
    if _embedding_model is None:
        print(f"Loading embedding model: {EMBEDDING_MODEL_NAME} ...")
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        print("Embedding model loaded successfully.")
    return _embedding_model


def get_embedding(text):
    """Convert a single string (like a user question) into a list of floats."""
    model = get_embedding_model()
    vector = model.encode(text, normalize_embeddings=True)
    return vector.tolist()


def get_embeddings(texts):
    """Convert a list of strings (document chunks) into a list of vectors."""
    model = get_embedding_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return vectors.tolist()


if __name__ == "__main__":
    sample_text = "What are the personal loan foreclosure charges?"
    vec = get_embedding(sample_text)
    print(f"Model: {EMBEDDING_MODEL_NAME}")
    print(f"Vector dimension: {len(vec)}")
