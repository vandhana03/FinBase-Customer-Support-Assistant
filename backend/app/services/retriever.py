"""
retriever.py - Step 6 of the RAG pipeline.

Takes a customer's question, embeds it with the same embedding model used
during indexing, searches ChromaDB, applies a relevance threshold, and
returns the most relevant chunks along with their source metadata.
"""

import math
import re
from collections import Counter

from app.config import (
    HYBRID_BM25_WEIGHT,
    HYBRID_SEMANTIC_WEIGHT,
    MAX_DISTANCE_THRESHOLD,
    RETRIEVAL_MODE,
    TOP_K,
)
from app.services.embeddings import get_embedding
from app.services.vector_store import get_collection, get_vector_store

# Simple keyword rules for optional metadata filtering.
# If a question clearly matches ONE category, we can filter to it.
# If it matches zero or multiple categories, we search ALL documents.
CATEGORY_KEYWORDS = {
    "fixed_deposits_wealth": [
        "fixed deposit", "fd ", "senior citizen", "premature", "tds",
        "form 15g", "form 15h", "mutual fund", "sip", "digital gold",
        "mmtc", "dicgc", "cryptocurrency", "bitcoin", "agricultural", "chit fund",
    ],
    "payments_upi": [
        "upi", "auto-reversal", "reversal", "failed transaction", "u69",
        "u16", "u30", "u88", "cooling period", "pin reset", "chargeback",
        "merchant dispute", "provisional credit", "wrong person",
    ],
    "credit_cards": [
        "credit card", "finbase neo", "finbase luxe", "finbase metal",
        "lounge", "foreign currency markup", "forex markup", "minimum amount due",
        "mad ", "grace period", "apr", "cash advance", "freeze my credit card",
        "over-limit", "card replacement",
    ],
    "savings_banking": [
        "savings account", "minimum balance", "mab", "zero balance",
        "virtual debit card", "physical debit card", "atm withdrawal",
        "imps", "neft", "rtgs", "account closure", "interest slab",
    ],
    "personal_loans": [
        "personal loan", "foreclosure", "part-prepayment", "prepayment",
        "cibil", "experian", "foir", "processing fee", "emi bounce",
        "bounce charge", "noc", "loan tenure", "pl-micro", "pl-core",
    ],
    "kyc_security": [
        "video kyc", "v-kyc", "ovd", "officially valid document",
        "minimum kyc", "full kyc", "dormant", "inactive account",
        "zero liability", "fraud helpline", "2fa", "two-factor",
        "aadhaar", "pan card", "passport", "driving license", "voter id",
    ],
}


def detect_category(query):
    """
    Detect a single product category only when the question clearly
    mentions one product area. Returns None for general or multi-product queries.
    """
    padded = f" {query.lower().strip()} "
    matched_categories = []

    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in padded for keyword in keywords):
            matched_categories.append(category)

    # Only filter when exactly one category matches
    if len(matched_categories) == 1:
        return matched_categories[0]
    return None


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def bm25_rank(query, documents, metadatas, top_n=20):
    """Small dependency-free BM25 ranker over the ChromaDB document corpus."""
    if not documents:
        return []

    query_terms = _tokenize(query)
    if not query_terms:
        return []

    tokenized = [_tokenize(document) for document in documents]
    lengths = [len(tokens) for tokens in tokenized]
    average_length = (sum(lengths) / len(lengths)) if lengths else 1.0
    document_frequencies = Counter()
    for tokens in tokenized:
        document_frequencies.update(set(tokens))

    k1 = 1.5
    b = 0.75
    corpus_size = len(documents)
    scores = []

    for index, tokens in enumerate(tokenized):
        term_counts = Counter(tokens)
        score = 0.0
        for term in set(query_terms):
            frequency = term_counts.get(term, 0)
            if not frequency:
                continue
            df = document_frequencies.get(term, 0)
            idf = math.log(1 + ((corpus_size - df + 0.5) / (df + 0.5)))
            denominator = frequency + k1 * (
                1 - b + b * (lengths[index] / average_length)
            )
            score += idf * ((frequency * (k1 + 1)) / denominator)
        if score > 0:
            scores.append((index, score))

    scores.sort(key=lambda item: item[1], reverse=True)
    return [
        {
            "text": documents[index],
            "metadata": metadatas[index] or {},
            "bm25_score": round(score, 6),
        }
        for index, score in scores[:top_n]
    ]


def retrieve_chunks(
    query,
    top_k=TOP_K,
    use_category_filter=True,
    max_distance=MAX_DISTANCE_THRESHOLD,
    retrieval_mode=None,
):
    """
    Search the ChromaDB vector store for chunks relevant to `query`.

    Returns a list of dicts sorted from best match to worst match:
    {
        "text": "...",
        "metadata": {...},
        "distance": 0.32,
        "relevance_score": 0.68
    }
    """
    cleaned_query = " ".join((query or "").strip().split())
    if not cleaned_query:
        return []

    collection = get_collection()
    vector_store = get_vector_store()
    total_records = collection.count()
    if total_records == 0:
        return []

    query_embedding = get_embedding(cleaned_query)
    mode = (retrieval_mode or RETRIEVAL_MODE).strip().lower()
    n_results = min(max(top_k * 3 if mode == "hybrid" else top_k, top_k), total_records)

    where_filter = None
    if use_category_filter:
        detected = detect_category(cleaned_query)
        if detected:
            where_filter = {"category": detected}

    # First run the search (with category filter if one was confidently detected)
    results = vector_store.similarity_search_by_vector_with_relevance_scores(
        query_embedding,
        k=n_results,
        filter=where_filter,
    )

    documents = [document.page_content for document, _ in results]
    metadatas = [document.metadata for document, _ in results]
    distances = [distance for _, distance in results]

    # Safety fallback: if category filter found nothing close enough, retry across all docs
    if where_filter and (not distances or min(distances) > max_distance):
        results = vector_store.similarity_search_by_vector_with_relevance_scores(
            query_embedding,
            k=n_results,
        )
        documents = [document.page_content for document, _ in results]
        metadatas = [document.metadata for document, _ in results]
        distances = [distance for _, distance in results]

    semantic_hits = []
    for doc_text, metadata, distance in zip(documents, metadatas, distances):
        # For normalized vectors in Chroma cosine space, similarity = 1 - distance
        relevance_score = round(max(0.0, min(1.0, 1.0 - float(distance))), 3)

        # Safeguard 1: exclude irrelevant chunks above the distance threshold
        if distance <= max_distance:
            semantic_hits.append(
                {
                    "text": doc_text,
                    "metadata": metadata or {},
                    "distance": round(float(distance), 4),
                    "relevance_score": relevance_score,
                }
            )

    if mode != "hybrid":
        return semantic_hits[:top_k]

    corpus = collection.get(
        include=["documents", "metadatas"],
        where=where_filter if where_filter else None,
    )
    corpus_documents = corpus.get("documents", [])
    corpus_metadatas = corpus.get("metadatas", [])
    keyword_hits = bm25_rank(cleaned_query, corpus_documents, corpus_metadatas, top_n=max(top_k * 3, 20))

    # Reciprocal-rank fusion retains the existing semantic top matches while
    # allowing exact financial terms and policy codes to improve ranking.
    rrf_scores = {}
    for rank, hit in enumerate(semantic_hits, start=1):
        key = (hit["text"], hit["metadata"].get("source", ""), hit["metadata"].get("page", 0))
        rrf_scores.setdefault(key, {"hit": hit, "score": 0.0})
        rrf_scores[key]["score"] += HYBRID_SEMANTIC_WEIGHT / (60 + rank)

    for rank, hit in enumerate(keyword_hits, start=1):
        key = (hit["text"], hit["metadata"].get("source", ""), hit["metadata"].get("page", 0))
        rrf_scores.setdefault(key, {"hit": hit, "score": 0.0})
        rrf_scores[key]["score"] += HYBRID_BM25_WEIGHT / (60 + rank)

    ranked = sorted(rrf_scores.values(), key=lambda item: item["score"], reverse=True)
    retrieved = []
    for item in ranked[:top_k]:
        hit = item["hit"]
        if hit.get("distance") is not None:
            # Preserve the semantic relevance value.
            retrieved.append(hit)
        else:
            retrieved.append(
                {
                    "text": hit["text"],
                    "metadata": hit["metadata"],
                    "distance": 1.0,
                    "relevance_score": round(min(1.0, 0.5 + item["score"]), 3),
                }
            )

    return retrieved


def build_citations(retrieved_chunks):
    """
    Build clean, deduplicated source references strictly from the actual
    metadata of retrieved chunks. The LLM is NOT allowed to invent citations.
    """
    citations = []
    seen = set()

    for chunk in retrieved_chunks:
        meta = chunk.get("metadata", {})
        source = meta.get("source", "Unknown document")
        section = meta.get("section", "General")
        page = meta.get("page", 0)
        policy_clause = meta.get("policy_clause", "")
        effective_date = meta.get("effective_date", "October 1, 2026")
        score = chunk.get("relevance_score", 0.0)

        unique_key = (source, section, page)
        if unique_key in seen:
            continue
        seen.add(unique_key)

        citations.append(
            {
                "document": source,
                "section": section,
                "page": int(page),
                "category": meta.get("category", "general"),
                "policy_clause": policy_clause,
                "effective_date": effective_date,
                "relevance_score": score,
            }
        )

    return citations


if __name__ == "__main__":
    test_queries = [
        "What is the minimum FD deposit?",
        "How long does UPI auto-reversal take?",
        "What is the Neo credit card cashback?",
        "Is the FinBase savings account zero balance?",
        "What is the loan foreclosure charge?",
        "Which documents are accepted for KYC?",
    ]
    for q in test_queries:
        hits = retrieve_chunks(q, top_k=3)
        print(f"\nQuery: {q}")
        for h in hits:
            m = h["metadata"]
            print(f"  -> {m.get('source')} | p.{m.get('page')} | score={h['relevance_score']} | {m.get('section')}")
