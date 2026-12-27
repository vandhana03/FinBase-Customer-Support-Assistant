"""
chat.py - FastAPI routes for asking questions and managing chat sessions.

Endpoints:
- POST /api/chat   -> Main RAG endpoint (retrieve + generate + cite sources)
- POST /api/reset  -> Clear conversation history for a session
- GET  /api/status -> Check how many chunks are indexed in ChromaDB
"""

import logging
import re
import time
from fastapi import APIRouter, HTTPException, Request

from app.schemas.chat_schema import ChatRequest, ChatResponse, ResetRequest
from app.services.llm_service import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    generate_grounded_answer,
    generate_context_fallback_answer,
    rewrite_followup_query,
)
from app.services.retriever import build_citations, retrieve_chunks
from app.services.vector_store import get_store_count

router = APIRouter(prefix="/api", tags=["Chat"])
logger = logging.getLogger("finbase_api")

# Simple in-memory dictionary to store chat history per conversation_id.
# Example: {"session_001": [{"role": "user", "content": "..."}, ...]}
conversation_store = {}
answer_cache = {}
MAX_CONVERSATIONS = 100
MAX_MESSAGES_PER_SESSION = 10
MAX_ANSWER_CACHE_ENTRIES = 100
GREETING_RESPONSE = (
    "Hi there! Welcome to FinBase Support. I'm your virtual assistant and can "
    "help with accounts, UPI and payments, credit cards, loans, fixed deposits, "
    "and KYC. What can I help you with today?"
)
SOCIAL_GREETING_RESPONSE = (
    "Hi! I'm doing well, thank you for asking. I'm your FinBase support "
    "assistant and can help with accounts, UPI and payments, credit cards, "
    "loans, fixed deposits, and KYC. What can I help you with today?"
)
GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hi there",
    "hello there",
    "good morning",
    "good afternoon",
    "good evening",
}


def prune_conversation_store():
    """Bound in-memory session memory in a long-running process."""
    if len(conversation_store) <= MAX_CONVERSATIONS:
        return
    oldest_ids = list(conversation_store)[: len(conversation_store) - MAX_CONVERSATIONS]
    for conversation_id in oldest_ids:
        conversation_store.pop(conversation_id, None)


def cache_key(question):
    return " ".join((question or "").strip().lower().split())


def is_greeting(question):
    normalized = re.sub(r"[^a-z0-9]+", " ", (question or "").casefold()).strip()
    if normalized in GREETINGS:
        return True
    return re.fullmatch(
        r"(?:hi|hello|hey)(?: there)? "
        r"(?:how are you(?: doing)?(?: today)?|how is it going|hows it going)",
        normalized,
    ) is not None


def greeting_response(question):
    normalized = re.sub(r"[^a-z0-9]+", " ", (question or "").casefold()).strip()
    if "how are you" in normalized or "how is it going" in normalized or "hows it going" in normalized:
        return SOCIAL_GREETING_RESPONSE
    return GREETING_RESPONSE


def put_answer_cache(question, answer, sources, grounded):
    key = cache_key(question)
    answer_cache[key] = {
        "answer": answer,
        "sources": sources,
        "grounded": grounded,
    }
    if len(answer_cache) > MAX_ANSWER_CACHE_ENTRIES:
        answer_cache.pop(next(iter(answer_cache)))


@router.get("/status")
def status(request: Request):
    """Return basic health details about the vector database."""
    try:
        chunk_count = get_store_count()
        startup_error = getattr(request.app.state, "startup_error", None)
        return {
            "status": "degraded" if startup_error else "ok",
            "indexed_chunks": chunk_count,
            "knowledge_base_ready": chunk_count > 0,
            "startup_error": startup_error,
        }
    except Exception as error:
        logger.error("Status check failed: %s", error)
        raise HTTPException(status_code=500, detail="Could not read vector database status.")


@router.post("/reset")
def reset_conversation(request: ResetRequest):
    """Clear stored conversation history for the given conversation_id."""
    conversation_store.pop(request.conversation_id, None)
    return {
        "message": "Conversation reset successfully.",
        "conversation_id": request.conversation_id,
    }


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, http_request: Request):
    """
    Main RAG customer support endpoint.

    Flow:
    1. Validate the question is not empty.
    2. Load conversation history for follow-up understanding.
    3. Rewrite short follow-up questions into standalone search queries.
    4. Retrieve relevant chunks from ChromaDB.
    5. If no relevant chunks are found, return a safe abstention message.
    6. Generate a grounded answer using the LLM.
    7. Attach citations strictly from actual retrieved metadata.
    8. Save the turn in conversation history and return JSON.
    """
    start_time = time.time()

    question = (request.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a non-empty question.")

    conversation_id = (request.conversation_id or "default_session").strip()
    if "\x00" in conversation_id:
        raise HTTPException(status_code=400, detail="Invalid conversation ID.")
    history = conversation_store.get(conversation_id, [])
    prune_conversation_store()

    if is_greeting(question):
        answer = greeting_response(question)
        greeting_history = conversation_store.setdefault(conversation_id, [])
        greeting_history.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        )
        conversation_store[conversation_id] = greeting_history[-MAX_MESSAGES_PER_SESSION:]
        prune_conversation_store()
        return ChatResponse(
            answer=answer,
            sources=[],
            grounded=True,
            conversation_id=conversation_id,
        )

    # Check if the vector store actually has indexed PDF chunks
    try:
        if get_store_count() == 0:
            startup_error = getattr(http_request.app.state, "startup_error", None)
            detail = (
                f"Knowledge-base indexing failed at startup ({startup_error}). "
                "Check backend logs and OpenAI embedding API credentials/quota."
                if startup_error
                else (
                    "The knowledge base is empty. Please add sample_1.pdf to sample_6.pdf "
                    "in backend/data/ and run: python -m app.services.vector_store"
                )
            )
            raise HTTPException(
                status_code=503,
                detail=detail,
            )
    except HTTPException:
        raise
    except Exception as error:
        logger.error("Vector store error: %s", error)
        raise HTTPException(status_code=500, detail="Vector database is temporarily unavailable.")

    # Step 3: Resolve follow-up context (history is NOT used as a source of facts)
    standalone_query = rewrite_followup_query(question, history)

    cached = answer_cache.get(cache_key(standalone_query))
    if cached:
        updated_history = conversation_store.setdefault(conversation_id, [])
        updated_history.append({"role": "user", "content": question})
        updated_history.append({"role": "assistant", "content": cached["answer"]})
        conversation_store[conversation_id] = updated_history[-MAX_MESSAGES_PER_SESSION:]
        prune_conversation_store()
        return ChatResponse(
            answer=cached["answer"],
            sources=cached["sources"],
            grounded=cached["grounded"],
            conversation_id=conversation_id,
            standalone_query=standalone_query if standalone_query != question else None,
        )

    # Step 4: Retrieve relevant chunks from ChromaDB
    try:
        retrieved_chunks = retrieve_chunks(standalone_query)
    except Exception as error:
        logger.error("Retrieval error: %s", error)
        raise HTTPException(status_code=500, detail="Failed to search the knowledge base.")

    # Step 5: Safe abstention if nothing relevant passed the threshold
    if not retrieved_chunks:
        history_for_turn = conversation_store.setdefault(conversation_id, [])
        history_for_turn.extend(
            [
                {"role": "user", "content": question},
                {"role": "assistant", "content": INSUFFICIENT_CONTEXT_MESSAGE},
            ]
        )
        conversation_store[conversation_id] = history_for_turn[-MAX_MESSAGES_PER_SESSION:]
        prune_conversation_store()
        return ChatResponse(
            answer=INSUFFICIENT_CONTEXT_MESSAGE,
            sources=[],
            grounded=False,
            conversation_id=conversation_id,
            standalone_query=standalone_query if standalone_query != question else None,
        )

    # Step 6: Generate grounded answer using OpenAI
    try:
        llm_result = generate_grounded_answer(standalone_query, retrieved_chunks)
    except ValueError as error:
        # Usually missing OPENAI_API_KEY
        logger.error("LLM configuration error: %s", error)
        raise HTTPException(status_code=503, detail=str(error))
    except Exception as error:
        logger.error("LLM generation error: %s", error)
        llm_result = generate_context_fallback_answer(standalone_query, retrieved_chunks)

    answer = llm_result["answer"]
    grounded = llm_result["grounded"]

    # Step 7: Only attach source references when the answer is grounded
    sources = build_citations(retrieved_chunks) if grounded else []
    put_answer_cache(standalone_query, answer, sources, grounded)

    # Step 8: Save conversation turn for future follow-up questions (keep last 10 messages)
    updated_history = conversation_store.setdefault(conversation_id, [])
    updated_history.append({"role": "user", "content": question})
    updated_history.append({"role": "assistant", "content": answer})
    conversation_store[conversation_id] = updated_history[-MAX_MESSAGES_PER_SESSION:]
    prune_conversation_store()

    elapsed_ms = round((time.time() - start_time) * 1000, 1)
    logger.info(
        "Handled query | session=%s | grounded=%s | sources=%d | latency=%.1fms",
        conversation_id,
        grounded,
        len(sources),
        elapsed_ms,
    )

    return ChatResponse(
        answer=answer,
        sources=sources,
        grounded=grounded,
        conversation_id=conversation_id,
        standalone_query=standalone_query if standalone_query != question else None,
    )
