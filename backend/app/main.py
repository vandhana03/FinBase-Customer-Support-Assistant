"""
main.py - Entry point for the FinBase FastAPI backend.

Run from the backend/ folder:
    uvicorn app.main:app --reload

Interactive API docs will be available at:
    http://127.0.0.1:8000/docs
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import EMBEDDING_MODEL_NAME, FRONTEND_URL
from app.routes.chat import router as chat_router
from app.services.vector_store import get_collection, get_store_count, index_documents
from app.services.embeddings import get_embedding

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("finbase_app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs once when FastAPI starts up.
    If the vector store is empty and PDFs exist in backend/data/, it builds
    the index automatically. This also keeps deployments safe on hosts with
    temporary storage.
    """
    startup_error = None
    try:
        count = get_store_count()
        collection_metadata = get_collection().metadata or {}
        stored_embedding_model = collection_metadata.get("embedding_model")
        if count > 0 and stored_embedding_model != EMBEDDING_MODEL_NAME:
            logger.warning(
                "Vector store uses embedding model %s; rebuilding with %s.",
                stored_embedding_model or "unknown",
                EMBEDDING_MODEL_NAME,
            )
            result = index_documents(force_reindex=True)
        else:
            if count == 0:
                logger.info("Vector store is empty. Checking backend/data/ for PDFs to index...")
            result = index_documents(force_reindex=False)

        count = result.get("total_chunks", get_store_count())
        if count == 0:
            startup_error = "No PDF chunks could be indexed. Check backend/data/ and startup logs."
        else:
            logger.info("Vector store ready with %d stored chunks.", count)
    except Exception as error:
        provider_code = getattr(error, "code", None)
        code_detail = (
            f" (provider code {provider_code})"
            if isinstance(provider_code, int)
            else ""
        )
        startup_error = (
            f"Vector store startup failed: {type(error).__name__}{code_detail}"
        )
        logger.exception("Vector store startup failed")
    app.state.startup_error = startup_error
    try:
        app.state.indexed_chunks = get_store_count()
    except Exception:
        app.state.indexed_chunks = 0
    if app.state.indexed_chunks > 0:
        try:
            get_embedding("Warm up the FinBase retrieval embedding model.")
            logger.info("Embedding model warmed successfully.")
        except Exception:
            logger.exception("Embedding model warm-up failed")
    yield


app = FastAPI(
    title="FinBase Customer Support Assistant",
    description="RAG-powered AI customer support API grounded in FinBase financial policy PDFs.",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS so the React frontend can talk to the FastAPI backend
allowed_origins = [
    origin.strip()
    for origin in (
        f"{FRONTEND_URL},http://localhost:5173,http://127.0.0.1:5173,http://[::1]:5173,http://localhost:3000"
    ).split(",")
    if origin.strip()
]
# Remove duplicates while preserving order
allowed_origins = list(dict.fromkeys([origin for origin in allowed_origins if origin]))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register chat routes (/api/chat, /api/reset, /api/status)
app.include_router(chat_router)


@app.get("/")
def home():
    """Simple health check endpoint."""
    return {
        "message": "FinBase API is running",
        "docs": "/docs",
    }
