"""
vector_store.py - Step 5 of the RAG pipeline.

Stores document chunks, embeddings, and metadata in a persistent local ChromaDB
database so embeddings are NOT regenerated on every user question.

Also tracks SHA-256 hashes of each PDF in index_manifest.json so we avoid
duplicate indexing when restarting the app.
"""

import hashlib
import json
from pathlib import Path
import chromadb
from langchain_community.vectorstores import Chroma

from app.config import (
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    VECTOR_DB_PATH,
)
from app.services.document_loader import load_single_pdf
from app.services.preprocessing import preprocess_documents
from app.services.chunking import chunk_documents
from app.services.embeddings import get_embeddings

MANIFEST_FILE = VECTOR_DB_PATH / "index_manifest.json"

_client = None
_collection = None
_vector_store = None


def get_collection():
    """Return the persistent ChromaDB collection (creates it if missing)."""
    global _client, _collection
    if _collection is None:
        VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(VECTOR_DB_PATH))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL_NAME},
        )
    return _collection


def get_vector_store():
    """Return the LangChain Chroma adapter for vector similarity searches."""
    global _vector_store
    if _vector_store is None:
        get_collection()
        _vector_store = Chroma(
            client=_client,
            collection_name=COLLECTION_NAME,
            embedding_function=None,
        )
    return _vector_store


def calculate_file_hash(file_path):
    """Calculate SHA-256 hash of a PDF file to detect if it changed."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()


def load_manifest():
    """Read the manifest JSON that tracks which PDFs are already indexed."""
    if MANIFEST_FILE.exists():
        with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def save_manifest(manifest):
    """Save the updated index manifest to disk."""
    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


def index_documents(data_dir=None, force_reindex=False):
    """
    Build or update the ChromaDB vector store from the PDFs in backend/data/.

    - If a PDF is unchanged and already indexed, it is skipped.
    - If a PDF is new or modified (or force_reindex=True), its old chunks
      are deleted and fresh chunks + embeddings are inserted.
    """
    global _collection, _vector_store

    folder = Path(data_dir) if data_dir else DATA_DIR
    if not folder.exists():
        print(f"Data directory not found: {folder}")
        return {"indexed_files": [], "skipped_files": [], "total_chunks": 0}

    pdf_files = sorted(folder.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {folder}. Add sample_1.pdf to sample_6.pdf first.")
        return {"indexed_files": [], "skipped_files": [], "total_chunks": get_collection().count()}

    collection = get_collection()
    manifest = {} if force_reindex else load_manifest()

    if force_reindex:
        _client.delete_collection(name=COLLECTION_NAME)
        _collection = None
        _vector_store = None
        collection = get_collection()
        save_manifest(manifest)

    indexed_files = []
    skipped_files = []

    for pdf_file in pdf_files:
        file_hash = calculate_file_hash(pdf_file)
        previous_entry = manifest.get(pdf_file.name, {})
        previous_hash = previous_entry.get("hash")

        if (
            not force_reindex
            and previous_hash == file_hash
            and previous_entry.get("embedding_model") == EMBEDDING_MODEL_NAME
            and collection.count() > 0
        ):
            print(f"Skipping {pdf_file.name} (already indexed and unchanged).")
            skipped_files.append(pdf_file.name)
            continue

        print(f"\nIndexing {pdf_file.name} ...")
        # Remove old chunks for this file before adding updated ones
        collection.delete(where={"source": pdf_file.name})

        # Step 1 -> Step 2 -> Step 3 -> Step 4
        raw_pages = load_single_pdf(pdf_file)
        cleaned_pages = preprocess_documents(raw_pages)
        chunks = chunk_documents(cleaned_pages)

        if not chunks:
            print(f"No text chunks generated for {pdf_file.name}.")
            continue

        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [f"{pdf_file.stem}_chunk_{i:04d}" for i in range(len(chunks))]
        embeddings = get_embeddings(texts)

        # Store in ChromaDB in batches
        batch_size = 100
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            collection.add(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

        manifest[pdf_file.name] = {
            "hash": file_hash,
            "chunks": len(chunks),
            "embedding_model": EMBEDDING_MODEL_NAME,
        }
        indexed_files.append(pdf_file.name)
        print(f"Stored {len(chunks)} chunks for {pdf_file.name}.")

    save_manifest(manifest)
    total = collection.count()
    print(f"\nDone! Total records in vector store: {total}")
    return {
        "indexed_files": indexed_files,
        "skipped_files": skipped_files,
        "total_chunks": total,
    }


def get_store_count():
    """Return total number of stored chunks in ChromaDB."""
    return get_collection().count()


if __name__ == "__main__":
    # Run from backend/ folder: python -m app.services.vector_store
    result = index_documents(force_reindex=False)
    print(result)
