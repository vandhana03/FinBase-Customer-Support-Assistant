# Run FinBase Locally (Git Bash on Windows)

This guide runs the React frontend and FastAPI backend directly on your computer. It does not use Docker.

## Prerequisites

- Git Bash
- Python 3.12 (Python 3.11 or newer is supported)
- Node.js and npm
- An OpenAI API key with access to the configured chat and embedding models

The six sample PDFs are included in `backend/data/`. The backend needs them to build its knowledge base.

## 1. Set Up the Backend

Open Git Bash at the repository root, then run:

```bash
cd backend
py -3.12 -m venv .venv
source .venv/Scripts/activate
python -m ensurepip --upgrade
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp -n .env.example .env
notepad.exe .env
```

In Notepad, set `OPENAI_API_KEY` to your own key, save the file, and close Notepad. Keep this key private; do not commit `backend/.env`.

Confirm that the sample PDFs are present while still in `backend/`:

```bash
ls data/*.pdf
```

## 2. Start the Backend

Keep the first Git Bash window open. From the `backend/` directory, run:

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

On startup, the backend checks the local ChromaDB index and indexes or updates the PDFs when needed. The first indexing run can take a few minutes and uses the OpenAI embeddings API.

Useful backend URLs:

- Health check: <http://127.0.0.1:8000/>
- API status: <http://127.0.0.1:8000/api/status>
- Interactive API docs: <http://127.0.0.1:8000/docs>

## 3. Start the Frontend

Open a second Git Bash window at the repository root, then run:

```bash
cd frontend
npm ci
cp -n .env.example .env
npm run dev
```

Open the local frontend URL printed by Vite, normally <http://localhost:5173>. The example frontend environment file points API requests to `http://127.0.0.1:8000`.

## 4. Try the Chat

Ask a question from one of the supported topics, such as:

> What is the minimum Fixed Deposit amount on FinBase?

The first request may take longer while the backend searches the knowledge base and calls OpenAI. Answers with retrieved information include source references.

Optional API smoke test from a third Git Bash window:

```bash
curl -sS -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the minimum Fixed Deposit amount on FinBase?","conversation_id":"local-test"}'
```

This chat request uses the configured OpenAI API and may incur API usage.

## 5. Run the Evaluation

After the backend has created the ChromaDB index, open another Git Bash window at the repository root and run:

```bash
cd backend
source .venv/Scripts/activate
python -m app.evaluation.evaluate
```

This runs retrieval evaluation and saves metrics to `app/evaluation/evaluation_results.json`. It still calls the OpenAI embeddings API, so `OPENAI_API_KEY` must be configured.

To compare retrieval configurations:

```bash
python -m app.evaluation.evaluate --compare
```

To also evaluate generated answers, citations, and abstentions:

```bash
python -m app.evaluation.evaluate --with-llm
```

The end-to-end run calls the OpenAI chat API and saves a per-question Markdown table to `app/evaluation/evaluation_results.md`; API usage may incur charges.

## Stop the Application

Press **Ctrl+C** in each Git Bash window running the backend and frontend.

## Troubleshooting

- **Backend reports a missing API key:** confirm `OPENAI_API_KEY` is set in `backend/.env`, then restart the backend.
- **Knowledge base is empty:** confirm all six PDFs are in `backend/data/`; restart the backend and check its startup logs.
- **Python dependency/import errors:** activate the backend virtual environment with `source .venv/Scripts/activate` from `backend/`, then rerun `python -m pip install -r requirements.txt`.
- **Port 8000 is already in use:** stop the process using it, or run the backend on another port and update `VITE_API_BASE_URL` in `frontend/.env` to match. Restart Vite after changing its environment file.
- **The frontend cannot reach the backend:** confirm the backend is running on port 8000 and `FRONTEND_URL` in `backend/.env` allows `http://localhost:5173`.

For Docker-based startup instructions, see the Docker section in the project README.
