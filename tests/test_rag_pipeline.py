"""
test_rag_pipeline.py - Simple Pytest unit tests for the FinBase RAG backend.

Run from the root project folder:
    pytest
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

# Make backend/ importable so `from app...` works
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient

from app.main import app
from app.services.chunking import chunk_documents
from app.services.llm_service import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    build_grounded_prompt,
    generate_context_fallback_answer,
    is_abstention_response,
)
from app.services.preprocessing import clean_text, fix_currency_symbols
from app.services.retriever import bm25_rank, build_citations, detect_category

client = TestClient(app)


def test_fix_currency_symbols():
    raw = "Minimum deposit is ■1,000 and max is ■50,00,000."
    assert fix_currency_symbols(raw) == "Minimum deposit is ₹1,000 and max is ₹50,00,000."


def test_clean_text_preserves_financial_values_and_headings():
    raw = (
        "Table of Contents\n"
        "• [Section 1: Policy Clause 1](#section-1)\n"
        "Section 3: Billing Cycle\n"
        "Finance charges are **3.49% per month** (41.88% p.a.).\n"
        "Minimum fee is ■250 plus 18% GST."
    )
    cleaned = clean_text(raw)
    assert "Table of Contents" not in cleaned
    assert "#section-1" not in cleaned
    assert "**" not in cleaned
    assert "Section 3: Billing Cycle" in cleaned
    assert "3.49% per month" in cleaned
    assert "₹250" in cleaned
    assert "18% GST" in cleaned


def test_chunk_documents_deduplicates_repeated_faqs():
    pages = [
        {
            "text": (
                "Section 23: Payments & UPI FAQ Directory (Items 1 - 100)\n"
                "Q001: What is the daily UPI limit? (Payment incident case 1)\n"
                "Under Section 1, the daily UPI limit is ₹1,00,000. [Reference Payments SOP Section: Clause PAY-SOP-001].\n"
                "Q011: What is the daily UPI limit? (Payment incident case 11)\n"
                "Under Section 1, the daily UPI limit is ₹1,00,000. [Reference Payments SOP Section: Clause PAY-SOP-011]."
            ),
            "metadata": {
                "source": "sample_2.pdf",
                "page": 9,
                "category": "payments_upi",
                "product_name": "Payments, UPI & Refund Settlement",
                "document_title": "FinBase Payments SOP",
                "effective_date": "October 1, 2026",
            },
        }
    ]
    chunks = chunk_documents(pages)
    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "sample_2.pdf"
    assert chunks[0].metadata["faq_id"] == "Q001"
    assert chunks[0].metadata["policy_clause"] == "PAY-SOP-001"
    assert "Q001:" in chunks[0].page_content


def test_detect_category_single_and_multi():
    assert detect_category("What is the personal loan foreclosure charge?") == "personal_loans"
    assert detect_category("What documents are accepted for Video KYC?") == "kyc_security"
    # Multi-product query should NOT force a single category filter
    assert detect_category("Compare UPI limit and personal loan foreclosure fee") is None


def test_build_citations_uses_actual_metadata():
    chunks = [
        {
            "text": "Foreclosure charge is 3%.",
            "metadata": {
                "source": "sample_5.pdf",
                "section": "Section 6: Prepayment, Part-Payment, and Foreclosure Guidelines",
                "page": 3,
                "category": "personal_loans",
                "policy_clause": "PL-REG-001",
                "effective_date": "October 1, 2026",
            },
            "relevance_score": 0.87,
        },
        # Duplicate reference should be deduplicated
        {
            "text": "Another excerpt from the same page and section.",
            "metadata": {
                "source": "sample_5.pdf",
                "section": "Section 6: Prepayment, Part-Payment, and Foreclosure Guidelines",
                "page": 3,
                "category": "personal_loans",
                "policy_clause": "PL-REG-001",
                "effective_date": "October 1, 2026",
            },
            "relevance_score": 0.72,
        },
    ]
    citations = build_citations(chunks)
    assert len(citations) == 1
    assert citations[0]["document"] == "sample_5.pdf"
    assert citations[0]["page"] == 3


def test_bm25_rank_prioritizes_policy_terms():
    documents = [
        "General savings account information.",
        "The personal loan foreclosure charge is 3% before 24 months.",
    ]
    metadatas = [
        {"source": "sample_4.pdf"},
        {"source": "sample_5.pdf"},
    ]
    hits = bm25_rank("personal loan foreclosure 24 months", documents, metadatas)
    assert hits
    assert hits[0]["metadata"]["source"] == "sample_5.pdf"


def test_grounded_prompt_and_abstention_detection():
    chunks = [
        {
            "text": "Minimum FD deposit is ₹1,000.",
            "metadata": {"source": "sample_1.pdf", "section": "Section 1", "page": 1},
        }
    ]
    prompt = build_grounded_prompt("What is the minimum FD deposit?", chunks)
    assert "sample_1.pdf" in prompt
    assert "₹1,000" in prompt
    assert is_abstention_response(INSUFFICIENT_CONTEXT_MESSAGE) is True
    assert is_abstention_response("The minimum FD deposit is ₹1,000.") is False


def test_openai_chat_completion_uses_configured_model_and_returns_content():
    from app.services import llm_service

    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="  grounded answer  "))]
    )
    with patch.object(llm_service, "get_openai_client", return_value=client):
        assert llm_service.call_openai("ground this answer") == "grounded answer"

    client.chat.completions.create.assert_called_once_with(
        model=llm_service.OPENAI_CHAT_MODEL,
        messages=[{"role": "user", "content": "ground this answer"}],
    )


def test_context_fallback_is_grounded_and_has_no_citation_invention():
    chunks = [
        {
            "text": "Senior citizens receive 8.00% p.a. on a 1-year Fixed Deposit.",
            "metadata": {"source": "sample_1.pdf", "section": "Section 1", "page": 1},
        }
    ]
    result = generate_context_fallback_answer(
        "What is the senior citizen FD rate?",
        chunks,
    )
    assert result["grounded"] is True
    assert "8.00%" in result["answer"]
    assert "temporarily unavailable" in result["answer"].lower()


def test_evaluation_results_render_as_markdown_table():
    from app.evaluation.evaluate import render_results_table

    table = render_results_table(
        [
            {
                "id": "E01",
                "question": "What is the FD minimum?",
                "expected_answer": "₹1,000",
            },
            {
                "id": "E02",
                "question": "Unsupported query",
                "expected_answer": "Abstain",
            },
        ],
        [
            {"id": "E01", "actual_answer": "₹1,000", "status": "PASS"},
            {"id": "E02", "actual_answer": "I couldn't find that information.", "status": "PASS"},
        ],
    )

    assert "| Test | Expected result | Actual result | Status |" in table
    assert "| E01: What is the FD minimum? | ₹1,000 | ₹1,000 | Pass |" in table
    assert "| E02: Unsupported query | Abstain | I couldn't find that information. | Pass |" in table


def test_home_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["message"] == "FinBase API is running"


def test_startup_reindexes_when_embedding_model_changed():
    from app.main import lifespan

    async def start_and_stop():
        async with lifespan(app):
            pass

    with (
        patch("app.main.get_store_count", return_value=477),
        patch(
            "app.main.get_collection",
            return_value=SimpleNamespace(metadata={"embedding_model": "legacy-embedding-model"}),
        ),
        patch("app.main.index_documents", return_value={"total_chunks": 477}) as index,
        patch("app.main.get_embedding"),
    ):
        asyncio.run(start_and_stop())

    index.assert_called_once_with(force_reindex=True)


def test_embedding_helpers_use_openai_for_queries_and_documents():
    from app.services import embeddings

    embeddings.get_embedding.cache_clear()
    response = SimpleNamespace(
        data=[
            SimpleNamespace(index=1, embedding=[2.0]),
            SimpleNamespace(index=0, embedding=[1.0]),
        ]
    )
    client = SimpleNamespace(embeddings=SimpleNamespace(create=Mock(return_value=response)))
    with patch.object(embeddings, "get_openai_client", return_value=client):
        assert embeddings.get_embedding("query") == [1.0]
        assert embeddings.get_embedding("query") == [1.0]
        assert embeddings.get_embeddings(["first", "second"]) == [[1.0], [2.0]]

    embeddings.get_embedding.cache_clear()
    assert client.embeddings.create.call_args_list == [
        call(model=embeddings.EMBEDDING_MODEL_NAME, input=["query"]),
        call(model=embeddings.EMBEDDING_MODEL_NAME, input=["first", "second"]),
    ]


def test_chat_rejects_empty_question():
    response = client.post("/api/chat", json={"question": "   ", "conversation_id": "t1"})
    assert response.status_code == 400


def test_chat_greeting_is_interactive_without_knowledge_base():
    from app.routes.chat import conversation_store

    conversation_id = "greeting-test"
    with patch("app.routes.chat.get_store_count", side_effect=AssertionError("should not retrieve")):
        response = client.post(
            "/api/chat",
            json={"question": "HI, how are you?", "conversation_id": conversation_id},
        )

    assert response.status_code == 200
    data = response.json()
    assert "doing well, thank you for asking" in data["answer"]
    assert "What can I help you with today?" in data["answer"]
    assert data["sources"] == []
    assert data["grounded"] is True
    assert conversation_store[conversation_id][-1] == {
        "role": "assistant",
        "content": data["answer"],
    }
    conversation_store.pop(conversation_id, None)


def test_chat_reports_startup_index_error_when_store_is_empty():
    original_error = getattr(app.state, "startup_error", None)
    app.state.startup_error = "Vector store startup failed: ClientError (provider code 429)"
    try:
        with patch("app.routes.chat.get_store_count", return_value=0):
            response = client.post(
                "/api/chat",
                json={"question": "Can I open a zero-balance account?", "conversation_id": "t-empty"},
            )
    finally:
        app.state.startup_error = original_error

    assert response.status_code == 503
    assert "provider code 429" in response.json()["detail"]


def test_reset_conversation_is_session_specific():
    from app.routes.chat import conversation_store

    conversation_store["session_a"] = [{"role": "user", "content": "one"}]
    conversation_store["session_b"] = [{"role": "user", "content": "two"}]

    response = client.post("/api/reset", json={"conversation_id": "session_a"})
    assert response.status_code == 200
    assert "session_a" not in conversation_store
    assert "session_b" in conversation_store

    conversation_store.pop("session_b", None)


@patch("app.routes.chat.get_store_count", return_value=10)
@patch("app.routes.chat.retrieve_chunks", return_value=[])
def test_chat_abstains_when_no_relevant_chunks(mock_retrieve, mock_count):
    response = client.post(
        "/api/chat",
        json={"question": "Does FinBase offer a 30-year home loan?", "conversation_id": "t2"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["grounded"] is False
    assert data["sources"] == []
    assert "couldn't find information" in data["answer"].lower()


@patch("app.routes.chat.get_store_count", return_value=10)
@patch(
    "app.routes.chat.retrieve_chunks",
    return_value=[
        {
            "text": "The foreclosure charge is 3% before 24 months plus 18% GST.",
            "metadata": {
                "source": "sample_5.pdf",
                "section": "Section 6: Prepayment, Part-Payment, and Foreclosure Guidelines",
                "page": 3,
                "category": "personal_loans",
                "policy_clause": "PL-REG-001",
                "effective_date": "October 1, 2026",
            },
            "distance": 0.25,
            "relevance_score": 0.75,
        }
    ],
)
@patch(
    "app.routes.chat.generate_grounded_answer",
    return_value={
        "answer": "The foreclosure charge before 24 months is 3% of the outstanding principal plus 18% GST.",
        "grounded": True,
    },
)
def test_chat_returns_grounded_answer_with_citations(mock_llm, mock_retrieve, mock_count):
    response = client.post(
        "/api/chat",
        json={"question": "What is the foreclosure charge within 18 months?", "conversation_id": "t3"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["grounded"] is True
    assert "3%" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document"] == "sample_5.pdf"
