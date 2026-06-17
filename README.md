# 📄 DocuMind - Developed and Provided By Srinath Kannan

Chat with your PDF documents using Retrieval-Augmented Generation (RAG), powered by **Google Gemini**, **LangChain**, and **FAISS**.

## Features

- Upload one or more PDF documents
- Automatic text extraction, chunking, and embedding
- Persistent FAISS vector store (survives restarts)
- Conversational chat with follow-up question support (history-aware retrieval)
- Source citations (filename + page) for every answer
- Clean, layered architecture (API / services / core) with typed exceptions and structured logging
- Dockerized backend (FastAPI) and frontend (Streamlit)

## Architecture

```
                 ┌────────────────────┐
                 │  Streamlit Frontend │
                 │  (upload + chat UI) │
                 └──────────┬──────────┘
                            │ HTTP (REST)
                 ┌──────────▼──────────┐
                 │     FastAPI API      │
                 │  /upload  /chat  /health
                 └──────────┬──────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                    │
┌───────▼───────┐  ┌────────▼────────┐  ┌────────▼────────┐
│ DocumentService │  │   ChatService   │  │   ChatHistoryStore │
│ (ingest pipeline)│  │ (session orchestration)│  (in-memory)  │
└───────┬───────┘  └────────┬────────┘  └─────────────────┘
        │                   │
┌───────▼───────┐  ┌────────▼────────┐
│  PyPDFLoader +  │  │   RAGPipeline    │
│  Text Splitter  │  │ (history-aware    │
└───────┬───────┘  │  retriever + QA)  │
        │           └────────┬────────┘
┌───────▼───────────────────▼────────┐
│      VectorStoreManager (FAISS)     │
└───────────────┬─────────────────────┘
                 │
        ┌────────▼────────┐
        │  Google Gemini    │
        │ (embeddings + LLM)│
        └───────────────────┘
```

### Project structure

```
documind/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, lifespan, DI wiring
│   │   ├── config.py                # Settings via pydantic-settings
│   │   ├── logger.py                # Logging setup
│   │   ├── exceptions.py            # Custom exceptions + handlers
│   │   ├── api/
│   │   │   ├── routes_upload.py     # POST /upload
│   │   │   ├── routes_chat.py       # POST /chat
│   │   │   └── routes_health.py     # GET /health
│   │   ├── core/
│   │   │   ├── embeddings.py        # Gemini embeddings factory
│   │   │   ├── vector_store.py      # FAISS persistence layer
│   │   │   ├── chat_memory.py       # Per-session chat history
│   │   │   └── rag_pipeline.py      # History-aware RAG chain
│   │   ├── services/
│   │   │   ├── document_service.py  # Upload -> chunk -> embed -> index
│   │   │   └── chat_service.py      # Session + RAG orchestration
│   │   └── models/
│   │       └── schemas.py           # Pydantic request/response models
│   ├── data/                        # Uploaded PDFs + FAISS index (volume)
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── app.py                       # Streamlit UI
│   ├── requirements.txt
│   └── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```
## Screenshots

![S1](Screenshots/S1.png)

![S2](Screenshots/S2.png)


## Prerequisites

- Python 3.12+
- A Gemini API key — create one at https://aistudio.google.com/app/apikey
- Docker + Docker Compose (for containerized deployment)

## Quick start — Docker (recommended)

```bash
# 1. Clone/extract the project, then from the project root:
cp .env.example .env

# 2. Edit .env and set your real key:
#    GEMINI_API_KEY=AIza...

# 3. Build and start both services
docker compose up --build

# Backend:  http://localhost:8000  (docs at /docs)
# Frontend: http://localhost:8501
```

Uploaded PDFs and the FAISS index persist in `./backend/data` via a bind-mounted volume, so they survive `docker compose down` / restarts.

To stop:

```bash
docker compose down
```

## Local development (without Docker)

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp ../.env.example .env     # then edit .env with your GEMINI_API_KEY
uvicorn app.main:app --reload --port 8000
```

The API will be live at `http://localhost:8000`, with interactive Swagger docs at `http://localhost:8000/docs`.

### 2. Frontend

In a second terminal:

```bash
cd frontend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export BACKEND_URL=http://localhost:8000   # Windows: set BACKEND_URL=...
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## API reference

### `POST /upload`

Upload and index a PDF.

- **Body**: `multipart/form-data` with field `file` (PDF only)
- **Response**:
  ```json
  {
    "document_id": "a1b2c3...",
    "filename": "report.pdf",
    "pages": 12,
    "chunks": 47,
    "message": "Document processed and indexed successfully."
  }
  ```

### `POST /chat`

Ask a question over all indexed documents.

- **Body**:
  ```json
  { "question": "What were the key findings?", "session_id": null }
  ```
  Omit `session_id` on the first call; reuse the returned one for follow-up questions so chat history is preserved.
- **Response**:
  ```json
  {
    "session_id": "f9e8d7...",
    "answer": "The key findings were ...",
    "sources": [
      { "source": "report.pdf", "page": 3, "content": "..." }
    ]
  }
  ```

### `GET /health`

```json
{ "status": "ok", "app_name": "DocuMind", "vector_store_ready": true }
```

## Configuration (environment variables)

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Google Gemini API key |
| `GEMINI_CHAT_MODEL` | `gemini-2.5-flash` | Gemini chat model for answer generation |
| `GEMINI_EMBEDDING_MODEL` | `models/text-embedding-004` | Gemini embedding model |
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `RETRIEVER_TOP_K` | `4` | Number of chunks retrieved per question |
| `MAX_FILE_SIZE_MB` | `25` | Max accepted PDF size |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins (JSON list) |
| `BACKEND_URL` | `http://localhost:8000` | Used by the Streamlit frontend to reach the API |

> Gemini model names change over time — if `GEMINI_CHAT_MODEL` or `GEMINI_EMBEDDING_MODEL` returns a "model not found" error, check current available models at https://ai.google.dev/gemini-api/docs/models and update your `.env` accordingly.

## Production notes

- **Chat history** is currently stored in-process (`ChatHistoryStore`). For multi-instance deployments, replace it with a Redis-backed store behind the same `get` / `append` / `clear` interface.
- **Vector store** is a single FAISS index persisted to disk. For large-scale or multi-tenant use, consider a managed vector DB (e.g. Pinecone, Qdrant, pgvector) — the `VectorStoreManager` interface is small and easy to swap.
- **Secrets**: never commit `.env`. In production, inject `GEMINI_API_KEY` via your platform's secret manager (e.g. AWS Secrets Manager, GCP Secret Manager, Kubernetes Secrets).
- **Scaling**: the backend is stateless aside from the FAISS index and in-memory chat history, so it can run behind a load balancer once those two are externalized.
- **Observability**: structured logs are written to stdout in a consistent format; ship them to your log aggregator of choice (CloudWatch, Loki, Datadog, etc.).
- **Dependency note**: `langchain-community` (used for `PyPDFLoader` and the FAISS integration) is marked for eventual sunset upstream in favor of standalone integration packages. It is still actively published and widely used as of this writing; re-check `pip index versions langchain-community` periodically and watch the LangChain changelog before any major upgrade.

## Troubleshooting

- **"No documents have been indexed yet"** — upload at least one PDF via `/upload` or the sidebar before chatting.
- **"No extractable text found in this PDF"** — the PDF is likely scanned/image-only; run OCR (e.g. with `ocrmypdf`) before uploading.
- **Gemini errors (401/403)** — verify `GEMINI_API_KEY` is set and valid in `.env`.
- **Frontend shows "Backend unreachable"** — confirm the backend is running and `BACKEND_URL` points to the correct host/port (use `http://backend:8000` inside Docker Compose, `http://localhost:8000` locally).

## Developed & Provided

- **SRINATH KANNAN**
