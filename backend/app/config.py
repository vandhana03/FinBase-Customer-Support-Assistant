"""
config.py - Central settings for the FinBase RAG Customer Support Assistant.

This file loads values from backend/.env and sets default folder paths
and beginner-friendly RAG parameters in one easy-to-find place.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory is the "backend/" folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load variables from backend/.env (if the file exists)
load_dotenv(BASE_DIR / ".env")

# Folder paths
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
if not DATA_DIR.is_absolute():
    DATA_DIR = BASE_DIR / DATA_DIR

VECTOR_DB_PATH = Path(os.getenv("VECTOR_DB_PATH", str(BASE_DIR / "vector_store")))
if not VECTOR_DB_PATH.is_absolute():
    VECTOR_DB_PATH = BASE_DIR / VECTOR_DB_PATH

# OpenAI embeddings are stored in ChromaDB; changing this value triggers reindexing.
EMBEDDING_MODEL_NAME = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# ChromaDB collection name
COLLECTION_NAME = "finbase_knowledge_base"

# Chunking settings (starting values recommended in the assignment guide)
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100

# Retrieval settings
TOP_K = int(os.getenv("TOP_K", "4"))
# ChromaDB cosine distance is between 0 (identical) and 2 (opposite).
# Lower distance = better match. Chunks above this distance are treated as irrelevant.
MAX_DISTANCE_THRESHOLD = float(os.getenv("MAX_DISTANCE_THRESHOLD", "1.15"))

# Dense retrieval is the safest default. Optional hybrid retrieval combines
# cosine retrieval with a local BM25 keyword index.
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "semantic").strip().lower()
if RETRIEVAL_MODE not in {"semantic", "hybrid"}:
    RETRIEVAL_MODE = "semantic"
HYBRID_SEMANTIC_WEIGHT = float(os.getenv("HYBRID_SEMANTIC_WEIGHT", "0.65"))
HYBRID_BM25_WEIGHT = float(os.getenv("HYBRID_BM25_WEIGHT", "0.35"))

# OpenAI settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_TIMEOUT_SECONDS = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "20"))
OPENAI_FALLBACK_CHAT_MODELS = [
    model.strip()
    for model in os.getenv(
        "OPENAI_FALLBACK_CHAT_MODELS",
        "",
    ).split(",")
    if model.strip()
]

# Frontend origin for CORS
FRONTEND_URL = os.getenv("FRONTEND_URL", "http://localhost:5173")

# Mapping from PDF filename to category and readable title
PDF_METADATA = {
    "sample_1.pdf": {
        "category": "fixed_deposits_wealth",
        "product_name": "Fixed Deposits & Wealth Products",
        "document_title": "FinBase Fixed Deposits & Wealth Products Master Guidelines",
        "effective_date": "October 1, 2026",
    },
    "sample_2.pdf": {
        "category": "payments_upi",
        "product_name": "Payments, UPI & Refund Settlement",
        "document_title": "FinBase Payments, UPI & Refund Settlement SOP",
        "effective_date": "October 1, 2026",
    },
    "sample_3.pdf": {
        "category": "credit_cards",
        "product_name": "Credit Cards",
        "document_title": "FinBase Credit Cards Comprehensive Handbook & Cardholder Agreement",
        "effective_date": "October 1, 2026",
    },
    "sample_4.pdf": {
        "category": "savings_banking",
        "product_name": "Savings Accounts & Banking Operations",
        "document_title": "FinBase Digital Savings Accounts & Banking Operations Manual",
        "effective_date": "October 1, 2026",
    },
    "sample_5.pdf": {
        "category": "personal_loans",
        "product_name": "Personal Loans",
        "document_title": "FinBase Personal Loans Master Policy & Operational Manual",
        "effective_date": "October 1, 2026",
    },
    "sample_6.pdf": {
        "category": "kyc_security",
        "product_name": "KYC, Compliance & Security",
        "document_title": "FinBase KYC Verification, Compliance & Security Master Document",
        "effective_date": "October 1, 2026",
    },
}
