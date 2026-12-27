# Run the FinBase Backend from Bash

These commands are for **Git Bash on Windows**. Start in the repository root.

## Requirements

- Python 3.12 (Python 3.11 or newer is supported)
- An OpenAI API key with access to the configured chat and embedding models
- The six PDFs (`sample_1.pdf` through `sample_6.pdf`) in `backend/data`

## One-time setup

```bash
cd backend

if [ ! -f .venv/Scripts/python.exe ]; then
  py -3.12 -m venv .venv
fi

source .venv/Scripts/activate
python -m ensurepip --upgrade
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [ ! -f .env ]; then
  cp .env.example .env
fi

notepad.exe .env
```

In `.env`, replace the placeholder `OPENAI_API_KEY` with your key. Keep the key private and do not commit `.env`.

## Start the server

Run this from the `backend` directory:

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

On the first start, the backend creates or updates the ChromaDB index using OpenAI embeddings. This may take a few minutes and requires a working API key.

## Check it

- Health endpoint: <http://127.0.0.1:8000/>
- Interactive API docs: <http://127.0.0.1:8000/docs>

To stop the development server, press **Ctrl+C** in its terminal. If port `8000` is already in use, stop the existing backend or change `--port 8000` to another port.
