# FinBase Project Changes and Implementation Summary

## Purpose

This document summarizes the work completed on the existing FinBase AI Customer Support Assistant project. It does not describe a rebuild; the changes extend and improve the existing FastAPI, React, RAG, ChromaDB, and OpenAI implementation.

## Technology Stack

- Python 3.12
- FastAPI
- Uvicorn
- PyMuPDF
- OpenAI `text-embedding-3-small` embeddings stored in ChromaDB
- ChromaDB
- OpenAI chat and embeddings through the `openai` SDK
- React 18
- Vite
- Pytest

## Changes Made

### Backend Configuration

Updated:

- `backend/app/config.py`
- `backend/.env.example`

Changes:

- Added environment configuration for:
  - `TOP_K`
  - `MAX_DISTANCE_THRESHOLD`
  - `RETRIEVAL_MODE`
  - `OPENAI_CHAT_MODEL`
  - `OPENAI_FALLBACK_CHAT_MODELS`
  - `OPENAI_EMBEDDING_MODEL`
  - `OPENAI_TIMEOUT_SECONDS`
- Configured OpenAI chat and embedding models through environment variables.
- Added configurable semantic or hybrid retrieval.
- Added configurable retrieval threshold and result count.

The real `backend/.env` file was not overwritten or displayed. It must remain excluded from Git.

### Application Startup

Updated:

- `backend/app/main.py`

Changes:

- Startup now records vector-store indexing failures in application state.
- Startup reports the number of indexed chunks.
- Startup rebuilds a stale vector index when its embedding model differs from the configured model.
- Empty-knowledge-base chat errors now expose safe startup failure details, including provider status codes.
- Startup attempts to warm the embedding model.
- `/api/status` can report degraded startup state instead of silently failing.
- CORS origin handling includes the React development origins.

### API Request and Session Handling

Updated:

- `backend/app/schemas/chat_schema.py`
- `backend/app/routes/chat.py`

Changes:

- Added question length validation.
- Added conversation ID length validation.
- Added null-character rejection for conversation IDs.
- Added bounded in-memory conversation history.
- Added a conversation limit to reduce memory growth.
- Added an in-memory answer cache for repeated questions.
- Added session-specific reset behavior.
- Preserved conversation isolation for separate session IDs.

### Retrieval

Updated:

- `backend/app/services/retriever.py`
- `backend/app/evaluation/evaluate.py`
- `backend/app/config.py`

Changes:

- Preserved the existing category-aware semantic retrieval.
- Added an optional dependency-free BM25 keyword ranker.
- Added optional hybrid retrieval with weighted reciprocal-rank fusion.
- Made retrieval mode configurable.
- Added configurable Top-K and distance threshold support.
- Preserved backend-generated citations from retrieved metadata.

The measured retrieval comparison showed that hybrid retrieval did not improve the existing semantic configuration, so semantic retrieval remains the default.

### OpenAI Answer Generation and Embeddings

Updated:

- `backend/app/services/llm_service.py`
- `backend/app/services/embeddings.py`
- `backend/app/services/openai_client.py`

Changes:

- Replaced the previous hosted LLM provider with OpenAI Chat Completions.
- Replaced the previous local embedding function with OpenAI embeddings.
- Shared a cached OpenAI client with configurable request timeout.
- Added configurable chat fallback models.
- Added a grounded context fallback for provider outages.
- Preserved strict grounding instructions.
- Preserved source citation construction in the backend rather than the LLM.
- The previous local embedding index is rebuilt automatically when the configured embedding model changes.

The context fallback clearly identifies that the live summarizer is unavailable and returns only retrieved policy text. It does not invent citations or financial values.

### Answer Performance

Updated:

- `backend/app/main.py`
- `backend/app/routes/chat.py`
- `backend/app/services/embeddings.py`

Changes:

- Added embedding-model startup warm-up.
- Added answer caching for repeated standalone queries.
- Added provider timeout handling.

Measured local performance:

- First chat call: approximately 2.22 seconds
- Repeated cached chat call: approximately 0.05 seconds
- `/api/status`: under 0.01 seconds

### Frontend API Connection

Updated:

- `frontend/src/services/api.js`
- `frontend/src/pages/SupportPage.jsx`
- `frontend/src/components/Header.jsx`
- `frontend/src/index.css`
- `frontend/.env.example`
- `frontend/.env`

Changes:

- Added local fallback API URL handling.
- Added backend status polling.
- Changed the header to display:
  - Online
  - Checking
  - Degraded
  - Offline
- Preserved the existing chat, suggested-question, reset, source, loading, and error components.
- Added local frontend API URL configuration for port `8001`.

`frontend/.env` is a local development configuration and contains no secret values.

### Docker and Deployment Preparation

Added:

- `backend/Dockerfile`
- `frontend/Dockerfile`
- `frontend/nginx.conf`
- `docker-compose.yml`
- `.dockerignore`

Changes:

- Added a Python/FastAPI container configuration.
- Added a React/Vite/Nginx container configuration.
- Added persistent Docker volume support for ChromaDB.
- Added frontend-to-backend Nginx proxy configuration.
- Added local Docker Compose startup support.

Docker Compose does not represent a public deployment.

### Testing

Updated:

- `tests/test_rag_pipeline.py`

Added or preserved tests for:

- Rupee-symbol cleanup
- Financial value preservation
- FAQ deduplication
- Category detection
- Citation metadata
- Grounded prompt construction
- Abstention detection
- Context fallback behavior
- BM25 ranking
- Session reset isolation
- Empty questions
- Unsupported questions
- Grounded API responses

Current test result:

- `13 passed`

### Evaluation

Updated:

- `backend/app/evaluation/evaluate.py`
- `backend/app/evaluation/evaluation_results.json`

Added evaluation support for:

- Semantic retrieval
- Hybrid retrieval
- Top-K comparison
- Category filter comparison
- Precision@K
- Recall@K
- Mean Reciprocal Rank
- Source hit rate
- End-to-end LLM evaluation hooks
- Citation and abstention detail generation

Measured 28-question retrieval comparison:

| Retrieval Configuration | Precision@K | Recall@K | MRR | Source Hit Rate |
| --- | --- | --- | --- | --- |
| Semantic, Top-K 3, filter enabled | 1.000 | 0.981 | 1.000 | 0.962 |
| Semantic, Top-K 4, filter enabled | 1.000 | 0.981 | 1.000 | 0.962 |
| Semantic, Top-K 5, filter enabled | 0.992 | 0.981 | 1.000 | 0.962 |
| Semantic, Top-K 4, filter disabled | 0.885 | 0.981 | 0.962 | 0.962 |
| Hybrid, Top-K 4, filter enabled | 1.000 | 0.981 | 1.000 | 0.962 |

The OpenAI end-to-end score has not been measured; it requires a valid API key and an index generated with the configured OpenAI embedding model.

### Documentation

Updated:

- `README.md`

Added:

- Docker deployment instructions
- Retrieval evaluation results
- Provider and deployment limitations
- Environment configuration documentation

Added:

- `CHANGES.md`
- `VIDEO_SCRIPT.md`

## UI Status

The existing UI is suitable for the assignment:

- Input field accepts custom questions, not only suggested questions.
- Suggested cards provide category examples.
- Messages display user and assistant responses.
- Loading state is present.
- Source references are expandable.
- Unsupported answers are identified.
- Conversation reset is available.
- The layout is responsive.

## Local Runtime

Backend:

```powershell
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Frontend:

```powershell
cd frontend
npm run dev
```

Backend status:

- `http://127.0.0.1:8001/api/status`

Frontend:

- `http://localhost:5173`

## Remaining Submission Work

1. Record the five-minute demonstration video.
2. Complete a reliable OpenAI end-to-end evaluation.
3. Deploy the frontend and backend publicly.
4. Use persistent storage or a hosted vector database for public deployment.
5. Add a public GitHub repository URL.
6. Add public frontend, backend, and video URLs to `README.md`.
7. Do not claim public deployment before credentials and hosting are verified.
