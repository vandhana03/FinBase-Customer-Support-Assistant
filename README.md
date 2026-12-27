# FinBase AI Customer Support Assistant (RAG)

**Live deployment:** [Frontend](https://vivacious-warmth-production.up.railway.app/) · [Backend API](https://finbase-customer-support-assistant-production-82265c16.up.railway.app) · [API docs](https://finbase-customer-support-assistant-production-82265c16.up.railway.app/docs)

## 1. Project Title
**FinBase AI Customer Support Assistant** — A Retrieval-Augmented Generation (RAG) customer support web application built with Python, FastAPI, OpenAI, ChromaDB, and React.

## 2. Problem Statement
General-purpose chatbots answer financial questions using pretrained knowledge, which often leads to outdated, wrong, or hallucinated figures (interest rates, penalties, GST charges, KYC rules, and UPI limits).

FinBase needs an AI customer support assistant that answers customer questions **only** from its six official financial policy PDFs, displays traceable source citations, supports follow-up questions, and safely abstains when information is not available.

## 3. Project Overview
This project implements a complete, beginner-friendly end-to-end RAG pipeline:
1. **Offline/Startup Ingestion**: Loads the 6 FinBase PDFs, extracts text and tables, cleans broken symbols, performs section-aware chunking with metadata, generates embeddings through OpenAI, and stores them in a persistent ChromaDB vector database.
2. **Online Query Handling**: Accepts a customer question in React, rewrites follow-up questions using session history, searches ChromaDB with a relevance threshold, sends only relevant context to an OpenAI chat model with strict grounding rules, and returns the answer with backend-verified citations.

## 4. Features
- Multi-PDF knowledge-base ingestion across 6 FinBase policy documents
- Table extraction formatted as structured `Header: Value` text
- Broken Rupee symbol (`■` → `₹`) cleanup and repeated FAQ/clause deduplication
- Section-aware chunking with source, page, section, category, clause, and effective-date metadata
- OpenAI `text-embedding-3-small` embeddings (1536 dimensions by default) with persistent ChromaDB storage
- SHA-256 hash manifest (`vector_store/index_manifest.json`) to avoid duplicate indexing
- Cosine distance threshold + strict grounded prompting to prevent hallucinations
- Safe abstention for unsupported questions (e.g., 30-year home loans, car loans)
- Backend-constructed source citations (the LLM cannot invent citation references)
- In-memory conversation memory for follow-up questions
- Clean responsive React chat UI with suggested categories, loading indicator, error handling, and expandable source cards
- Automated evaluation script (`Precision@K`, `Recall@K`, `MRR`, answer correctness, citation accuracy, abstention rate, and config comparison)
- Pytest unit tests for preprocessing, chunking, retrieval helpers, prompting, and FastAPI endpoints

## 5. Technology Stack
| Component | Technology | Why Chosen |
| --- | --- | --- |
| Language | Python 3.12 | Mature AI/ML and RAG ecosystem |
| Backend API | FastAPI + Uvicorn | Clean REST APIs with automatic `/docs` Swagger UI |
| PDF Extraction | PyMuPDF (`fitz`) | Fast text + table extraction per page |
| RAG framework | LangChain, LangChain Community, LangChain Text Splitters | Document objects, Chroma adapter, and recursive splitting |
| Embeddings | OpenAI `text-embedding-3-small` | Consistent hosted embeddings for document and query retrieval |
| Vector Database | ChromaDB (persistent disk) | Simple local setup with metadata filtering |
| LLM | OpenAI Chat Completions (`openai`) | Grounded generation with configurable model via `.env` |
| Frontend | React.js + Vite | Simple modular component-based chat interface |
| Testing | Pytest + FastAPI `TestClient` | Automated verification of RAG modules and API |

## 6. System Architecture
```mermaid
flowchart LR
    subgraph Ingestion ["Document Ingestion (Run Once / On Update)"]
        PDF["6 FinBase PDFs (sample_1..6.pdf)"] --> Loader["document_loader.py (PyMuPDF)"]
        Loader --> Prep["preprocessing.py (Clean & Fix ₹)"]
        Prep --> Chunk["chunking.py (Section-Aware + Dedup)"]
        Chunk --> Embed["embeddings.py (OpenAI embeddings)"]
        Embed --> DB["vector_store.py (ChromaDB Persistent)"]
    end

    subgraph Query ["Customer Query Flow (Per Message)"]
        UI["React Frontend"] --> API["FastAPI /api/chat"]
        API --> Hist["Conversation History & Follow-up Rewrite"]
        Hist --> Ret["retriever.py (Vector Search + Threshold)"]
        DB --> Ret
        Ret --> LLM["llm_service.py (OpenAI Grounded Prompt)"]
        LLM --> Cite["Backend Citation Mapping"]
        Cite --> UI
    end
```

*(Also see `architecture.png` in the project root.)*

## 7. RAG Pipeline Explanation
- **Step 1 — Document Loading** (`backend/app/services/document_loader.py`): Extracts text and tables from every page using PyMuPDF.
- **Step 2 — Preprocessing** (`backend/app/services/preprocessing.py`): Fixes `■` → `₹`, strips Table of Contents noise and `**` markdown symbols, joins wrapped lines cleanly, and preserves headings, numbers, percentages, and GST values.
- **Step 3 — Chunking** (`backend/app/services/chunking.py`): Groups content by section heading (`Section X: ...`), uses LangChain's `RecursiveCharacterTextSplitter` for 700-character chunks with 100-character overlap, keeps each FAQ question together with its answer, and skips repeated template/FAQ duplicates.
- **Step 4 — Embeddings** (`backend/app/services/embeddings.py`): Uses OpenAI's configurable embedding model (`text-embedding-3-small` by default, 1536 dimensions) for document and query embeddings. Query embeddings and the OpenAI client use bounded in-memory caches.
- **Step 5 — Vector Store** (`backend/app/services/vector_store.py`): Stores chunks, embeddings, and metadata in ChromaDB (`backend/vector_store/`). Chunks are represented as LangChain Documents, and the LangChain Community Chroma adapter handles vector searches. Uses SHA-256 hashes to skip unchanged PDFs.
- **Step 6 — Retrieval** (`backend/app/services/retriever.py`): Embeds the question, optionally filters by category when a single product is clearly mentioned (with automatic unfiltered fallback), excludes chunks above `MAX_DISTANCE_THRESHOLD`, and returns Top-K matches with relevance scores.
- **Step 7 — Grounded Generation** (`backend/app/services/llm_service.py`): Uses a LangChain prompt template to instruct the configured OpenAI chat model to answer strictly from retrieved excerpts, treat inputs as data (prompt injection protection), preserve numbers exactly, and abstain when context is insufficient.

Standalone greetings such as "Hi" are answered immediately with a friendly prompt for the customer's support topic, without querying the knowledge base.

## 8. Dataset Description
| File | Category | Content |
| --- | --- | --- |
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposit rates, senior citizen advantage, premature withdrawal, TDS/15G/15H, Mutual Funds & SIP, 24K Digital Gold, explicit exclusions |
| `sample_2.pdf` | `payments_upi` | UPI daily limits, 24-hour PIN reset cooling period, T+2 auto-reversal, ₹100/day delay compensation, error codes, disputes |
| `sample_3.pdf` | `credit_cards` | Neo, Luxe, and Metal cards, fees, waivers, cashback, lounge access, forex markup, APR, MAD, fee schedule |
| `sample_4.pdf` | `savings_banking` | Zero-balance savings account, tiered interest slabs, UPI/IMPS/NEFT/RTGS limits, ATM charges, debit cards |
| `sample_5.pdf` | `personal_loans` | Eligibility, CIBIL slabs, APR tiers, processing fee, EMI bounce, part-prepayment, foreclosure charges, grievance redressal |
| `sample_6.pdf` | `kyc_security` | Minimum & Full KYC, 5 OVDs, Video KYC prerequisites & hours, inactivity/dormancy, zero liability fraud policy, 2FA |

All six documents carry an effective date of **October 1, 2026**.

## 9. Document Preprocessing
- Replaces PDF-extracted square characters (`■`, `□`, `▪`, `◻`) before digits with `₹` without modifying any underlying numeric values.
- Removes markdown bold markers (`**`) and Table of Contents link clutter.
- Joins broken mid-sentence lines while preserving section headings, bullet lists, and structured table rows.
- Extracts `document_code` and `effective_date` from each PDF into metadata.

## 10. Chunking Strategy
- **Chunk size**: `700` characters
- **Chunk overlap**: `100` characters
- **Separators**: `["\n\n", "\n", ". ", " ", ""]` (LangChain `RecursiveCharacterTextSplitter`)
- **Section-aware**: Keeps the parent section heading attached at the top of split chunks.
- **FAQ-aware**: Keeps each `Qxxx` item paired with its answer in a single chunk.
- **Deduplication**: Repeated operational boilerplate sections and cycled FAQs (`Q001`–`Q100`) are deduplicated per PDF using a normalized fingerprint so unique policies are not crowded out of Top-K retrieval.

## 11. Embedding Model
- Model: `text-embedding-3-small` by default, configurable with `OPENAI_EMBEDDING_MODEL` (1536 dimensions by default)
- Both document indexing and query retrieval use OpenAI's embeddings API
- ChromaDB uses cosine distance; startup rebuilds the stored index when its recorded embedding model differs from the configured model

## 12. Vector Database
- **ChromaDB** persistent client stored at `backend/vector_store/`
- Collection name: `finbase_knowledge_base`
- Space: `cosine`
- Duplicate-indexing protection via SHA-256 hash manifest (`backend/vector_store/index_manifest.json`)
- On FastAPI startup, if the store is empty or uses a different embedding model and PDFs exist in `backend/data/`, ingestion runs automatically.

## 13. Retrieval Strategy
- Default `TOP_K = 4`
- `MAX_DISTANCE_THRESHOLD = 1.15` (cosine distance; chunks above this are rejected as irrelevant)
- Light single-product metadata filtering (`category`) with automatic fallback to unfiltered search if needed
- Cross-product or ambiguous queries search all six PDFs
- Relevance score displayed to the user: `round(1 - cosine_distance, 3)`

## 14. LLM and Prompt Strategy
- Uses the official `openai` SDK with `OPENAI_API_KEY` and `OPENAI_CHAT_MODEL` from `backend/.env`
- Prompt instructs the OpenAI chat model to:
  1. Treat context and user question strictly as data (prompt injection protection)
  2. Use only the retrieved excerpts (zero outside knowledge)
  3. Abstain with a standard fallback message when context is insufficient
  4. Preserve exact figures (`₹`, `%`, GST, `T+2 business days`, tenure cutoffs)
  5. Never mix policies across different products
- **Citation accuracy**: Citations are constructed purely by backend Python code from actual retrieved metadata.

## 15. API Documentation
Interactive Swagger documentation is automatically available at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Health check |
| `GET` | `/api/status` | Vector store chunk count and readiness |
| `POST` | `/api/chat` | Ask a question and get a grounded answer + citations |
| `POST` | `/api/reset` | Clear conversation memory for a session |

### Example Request (`POST /api/chat`)
```json
{
  "question": "What is the foreclosure charge if I close my personal loan within 18 months?",
  "conversation_id": "session_001"
}
```

### Example Response
```json
{
  "answer": "According to FinBase's Personal Loans policy, closing a personal loan before completing 24 months attracts a foreclosure charge of 3% of the outstanding principal plus 18% GST.",
  "sources": [
    {
      "document": "sample_5.pdf",
      "section": "Section 6: Prepayment, Part-Payment, and Foreclosure Guidelines",
      "page": 3,
      "category": "personal_loans",
      "policy_clause": "PL-REG-001",
      "effective_date": "October 1, 2026",
      "relevance_score": 0.78
    }
  ],
  "grounded": true,
  "conversation_id": "session_001",
  "standalone_query": null
}
```

## 16. Installation Instructions
### Prerequisites
- Python 3.11 or higher (tested with Python 3.12)
- Node.js LTS (tested with Node 24)
- Six dataset PDFs (`sample_1.pdf` to `sample_6.pdf`) placed inside `backend/data/`
- An OpenAI API key with access to the configured chat and embedding models

### Backend Setup
For copy-paste Git Bash setup, OpenAI configuration, and run commands, see [backend/README.md](./backend/README.md).

### Frontend Setup
```bash
cd frontend
npm install
```

## 17. Environment Variables
### `backend/.env` (copy from `backend/.env.example`)
```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_CHAT_MODEL=gpt-4o-mini
OPENAI_FALLBACK_CHAT_MODELS=
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_TIMEOUT_SECONDS=20
VECTOR_DB_PATH=./vector_store
DATA_DIR=./data
FRONTEND_URL=http://localhost:5173
TOP_K=4
MAX_DISTANCE_THRESHOLD=1.15
RETRIEVAL_MODE=semantic
```

### `frontend/.env` (copy from `frontend/.env.example`)
```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

Never commit real `.env` files to GitHub.

## 18. Running the Backend
From the `backend/` folder (with virtual environment activated):
```bash
# 1. Build the ChromaDB vector store from backend/data/*.pdf
python -m app.services.vector_store

# 2. Start the FastAPI server
uvicorn app.main:app --reload
```
Open `http://127.0.0.1:8000/docs` to test the API.

### Docker Deployment
Copy `backend/.env.example` to `backend/.env`, add a real OpenAI API key, then run from the repository root:

```bash
docker compose up --build
```

Open `http://localhost`. The `finbase_vector_store` Docker volume persists the index across container restarts.

## 19. Running the Frontend
From the `frontend/` folder:
```bash
npm run dev
```
Open `http://localhost:5173` in your browser.

## 20. Evaluation Methodology
The evaluation dataset (`backend/app/evaluation/test_questions.json`) contains **28 questions** covering all 6 PDFs and 8 question types:
- Direct factual, numerical, conditional, comparison, multi-condition, cross-document, paraphrased, and unanswerable questions.

Run unit tests (no API key or PDFs required):
```bash
pytest
```

Run RAG evaluation (after placing the 6 PDFs in `backend/data/` and indexing):
```bash
cd backend
# Retrieval metrics only (Precision@K, Recall@K, MRR, Hit Rate)
python -m app.evaluation.evaluate

# Compare Top-K (3, 4, 5) and metadata filtering ON vs OFF
python -m app.evaluation.evaluate --compare

# Full end-to-end evaluation with OpenAI (correctness, citations, abstention)
python -m app.evaluation.evaluate --with-llm
```

The end-to-end run prints and saves a per-question Markdown table to
`backend/app/evaluation/evaluation_results.md`. Expected results come from the
evaluation dataset; actual results and statuses are measured during that run.

## 21. Evaluation Results
Actual retrieval evaluation was run against the existing 28-question dataset (26 answerable, 2 unanswerable).

| Retrieval configuration | Precision@K | Recall@K | MRR | Source hit rate |
| --- | --- | --- | --- | --- |
| Semantic, Top-K 3, filter enabled | 1.000 | 0.981 | 1.000 | 0.962 |
| Semantic, Top-K 4, filter enabled | 1.000 | 0.981 | 1.000 | 0.962 |
| Semantic, Top-K 5, filter enabled | 0.992 | 0.981 | 1.000 | 0.962 |
| Semantic, Top-K 4, filter disabled | 0.885 | 0.981 | 0.962 | 0.962 |
| Hybrid BM25 + semantic, Top-K 4, filter enabled | 1.000 | 0.981 | 1.000 | 0.962 |

These are historical retrieval scores measured with the previous local embedding model, not results from the current OpenAI embedding configuration. Reindex and rerun evaluation before treating them as a current baseline. Semantic retrieval remains the default. Full OpenAI end-to-end answer correctness, citation accuracy, and abstention accuracy have not been measured here; `--with-llm` generates a measured per-question table for that run.

## 22. Deployment URL
- **Frontend URL**: <https://vivacious-warmth-production.up.railway.app/>
- **Backend API URL**: <https://finbase-customer-support-assistant-production-82265c16.up.railway.app>
- **API Docs URL**: <https://finbase-customer-support-assistant-production-82265c16.up.railway.app/docs>
- **5-Minute Demo Video URL**: Not recorded yet

## 23. Limitations
- Conversation memory is stored in memory (`dict`), so chat history resets when the backend restarts.
- Semantic search is the default; optional BM25 + semantic hybrid retrieval is available, but there is no cross-encoder reranking.
- Automated answer checks use required key terms and citation matches; manual review is still recommended, especially for nuanced answers.
- OpenAI API access, latency, quotas, and current model availability affect indexing and response generation.
- `sample_5.pdf` FAQ entries reference "Section 4.2" for foreclosure while the body places foreclosure in "Section 6.2"; both are preserved faithfully from the source PDF.

## 24. Future Improvements
- Improve hybrid retrieval and add cross-encoder reranking
- Persist conversation sessions in SQLite/PostgreSQL
- Add streaming LLM responses and cache expiry/invalidation
- Add production health checks and harden the existing Docker deployment
- Add a visual evaluation dashboard in the frontend
