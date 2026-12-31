# Highwatch AI — Google Drive RAG Platform

Highwatch AI is a local-first Retrieval-Augmented Generation (RAG) platform that connects to Google Drive, incrementally synchronizes PDF, Google Docs (exported as DOCX), and TXT documents, indexes them into FAISS + SQLite, and answers user questions grounded in those documents using a local Ollama LLM (`llama3.2:3b`).

## Demo Video

- [Watch the Highwatch AI Demo Video](https://drive.google.com/file/d/1ShILG87cHN6yDd6W0vGV99kDs9JmqcIJ/view?usp=sharing)

## Architecture

```
Google Drive (OAuth 2.0 + PKCE, Drive v3 & Changes API)
   │
   ▼
Ingestion Service (app/services/ingestion.py)
   ├── Download & Export (PDF / DOCX / TXT)
   ├── Text Extraction & Cleaning (PyMuPDF, python-docx incl. tables, NFKC)
   ├── Paragraph-Aware Chunking (app/processing/chunker.py)
   ├── Batch Embeddings (sentence-transformers/all-MiniLM-L6-v2, 384-dim)
   ├── FAISS IndexFlatIP + IndexIDMap2 (data/faiss_index/index.faiss)
   └── SQLite Metadata, Chunks & Sync Checkpoint (data/metadata.db)
   │
   ▼
RAG & LLM Layer (app/services/rag.py, app/services/llm.py)
   ├── Query Embedding -> FAISS Similarity Search -> SQLite Synced Chunks
   └── Grounded Prompt -> Ollama (llama3.2:3b) -> Answer + Source Attribution
   │
   ▼
FastAPI Backend (app/main.py)  ◄──►  React + Vite Dashboard (frontend/)
```

### Design Decisions: FAISS + SQLite

- **FAISS (`IndexFlatIP` wrapped in `IndexIDMap2`)**: Embeddings from `all-MiniLM-L6-v2` are L2-normalized, so inner product (`IndexFlatIP`) computes exact cosine similarity. Wrapping with `IndexIDMap2` allows associating each vector with the SQLite `chunks.vector_id` primary key and supporting targeted deletion (`remove_ids`) when documents are updated or deleted in Google Drive.
- **SQLite (`data/metadata.db`)**: Stores `documents` (with `doc_id`, `file_name`, `modified_time`, `content_hash`, `sync_status`, `last_synced_at`), `chunks` (with `ON DELETE CASCADE`), and `sync_state` (persisting the Google Drive `start_page_token` checkpoint and sync counters). Retrieval queries join `chunks` with `documents` filtering on `sync_status = 'synced'` so deleted or failed documents never appear in answers.

## Prerequisites

- Python 3.12+
- Node.js 18+ and npm
- [Ollama](https://ollama.com/) installed locally with `llama3.2:3b` pulled:
  ```bash
  ollama pull llama3.2:3b
  ```
- A Google Cloud project with the **Google Drive API** enabled and OAuth 2.0 Web Client credentials.

## Installation & Setup

### 1. Backend Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Environment Variables (`.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `APP_NAME` | `Highwatch AI` | Application title |
| `APP_ENV` | `development` | Environment name |
| `DEBUG` | `True` | Debug mode flag |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | FastAPI server bind address |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama API URL |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model for answer generation |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | SentenceTransformers model |
| `VECTOR_DB_PATH` | `data/faiss_index/index.faiss` | Persisted FAISS index file |
| `DATABASE_PATH` | `data/metadata.db` | SQLite database file |
| `DOCUMENT_STORAGE_PATH` | `data/documents` | Downloaded Drive documents folder |
| `TOP_K` | `5` | Default number of retrieved chunks |
| `CHUNK_SIZE` | `500` | Max characters per chunk (`.env.example`) |
| `CHUNK_OVERLAP` | `100` | Overlap characters between chunks |
| `GOOGLE_CLIENT_ID` | *(empty)* | Google OAuth Client ID |
| `GOOGLE_CLIENT_SECRET` | *(empty)* | Google OAuth Client Secret |
| `GOOGLE_REDIRECT_URI` | `http://localhost:8000/auth/callback` | OAuth callback URL |
| `GOOGLE_TOKEN_PATH` | `data/token.json` | Saved OAuth credentials path |

### 3. Google OAuth Setup

1. Open [Google Cloud Console](https://console.cloud.google.com/) and enable the **Google Drive API**.
2. Configure the OAuth Consent Screen (External/Testing, add your Google account as a test user, scope `https://www.googleapis.com/auth/drive.readonly`).
3. Create an **OAuth Client ID** (Application type: **Web application**).
4. Add `http://localhost:8000/auth/callback` to **Authorized redirect URIs**.
5. Copy the Client ID and Client Secret into `.env`.

### 4. Frontend Setup

```bash
cd frontend
npm install
```

## Running the Application

Start Ollama (if not already running):
```bash
ollama serve
```

Start the FastAPI backend:
```bash
./venv/bin/uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Start the React frontend:
```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

### Docker (Bonus)

Ensure Ollama is running on your host (`ollama serve`), then start both services:

```bash
docker compose up --build
```

### Deploying Backend on Render & Frontend on Vercel

1. **Push to GitHub** (with `data/` and `.env` untracked).
2. **Backend on Render ([render.yaml](render.yaml))**:
   - In Render, click **New + -> Blueprint** (or **Web Service** using `Dockerfile`) and select your repository.
   - Set these environment variables on `highwatch-ai-api`:
     - `GOOGLE_CLIENT_ID` & `GOOGLE_CLIENT_SECRET`
     - `GOOGLE_REDIRECT_URI` = `https://<your-render-api>.onrender.com/auth/callback`
     - `FRONTEND_URL` = `https://<your-vercel-app>.vercel.app`
     - `LLM_PROVIDER` = `openai_compatible`, `LLM_BASE_URL` = `https://api.groq.com/openai/v1`, `LLM_MODEL` = `llama-3.1-8b-instant`, `LLM_API_KEY` = `<your-groq-or-openai-key>`
     - `EMBEDDING_PROVIDER` = `hf_api`, `HF_TOKEN` = `<your-huggingface-read-token>`
3. **Frontend on Vercel ([frontend/vercel.json](frontend/vercel.json))**:
   - In Vercel, import the same GitHub repository and set **Root Directory** to `frontend`.
   - Framework Preset: **Vite** (`npm run build`, output `dist`).
   - Add environment variable: `VITE_API_BASE_URL` = `https://<your-render-api>.onrender.com`.
4. **Google Cloud Console**:
   - Add `https://<your-render-api>.onrender.com/auth/callback` to **Authorized redirect URIs**.

### Deploying Backend on Render & Frontend on Vercel

1. **Push to GitHub** (with `data/` and `.env` untracked).
2. **Backend on Render ([render.yaml](render.yaml))**:
   - In Render, click **New + -> Blueprint** (or **Web Service** using `Dockerfile`) and select your repository.
   - Set these environment variables on `highwatch-ai-api`:
     - `GOOGLE_CLIENT_ID` & `GOOGLE_CLIENT_SECRET`
     - `GOOGLE_REDIRECT_URI` = `https://<your-render-api>.onrender.com/auth/callback`
     - `FRONTEND_URL` = `https://<your-vercel-app>.vercel.app`
     - `LLM_PROVIDER` = `openai_compatible`, `LLM_BASE_URL` = `https://api.groq.com/openai/v1`, `LLM_MODEL` = `llama-3.1-8b-instant`, `LLM_API_KEY` = `<your-groq-or-openai-key>`
     - `EMBEDDING_PROVIDER` = `hf_api`, `HF_TOKEN` = `<your-huggingface-read-token>`
3. **Frontend on Vercel ([frontend/vercel.json](frontend/vercel.json))**:
   - In Vercel, import the same GitHub repository and set **Root Directory** to `frontend`.
   - Framework Preset: **Vite** (`npm run build`, output `dist`).
   - Add environment variable: `VITE_API_BASE_URL` = `https://<your-render-api>.onrender.com`.
4. **Google Cloud Console**:
   - Add `https://<your-render-api>.onrender.com/auth/callback` to **Authorized redirect URIs**.

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health and model configuration |
| `GET` | `/auth/google` | Start Google Drive OAuth PKCE flow (`select_account consent`) |
| `GET` | `/auth/callback` | OAuth callback handler (redirects to frontend `/sources`) |
| `GET` | `/auth/status` | Check Drive connection status and connected Gmail address |
| `GET` | `/drive/files` | List supported files in Google Drive |
| `POST` | `/sync-drive` | Run full or incremental sync (`{"force_full": false, "background": true}` returns `202`) |
| `GET` | `/sync-status` | Synchronization status, checkpoint, and vector/chunk counts |
| `GET` | `/documents` | List indexed documents and chunk counts |
| `POST` | `/ask` | Async RAG Q&A with caching and metadata filtering (`{"query": "...", "top_k": 5, "filters": {"mime_type": "application/pdf"}}`) |

## Sample Synchronization & Q&A Outputs

### Sample `POST /sync-drive` Output

```json
{
  "status": "completed",
  "mode": "full",
  "synced_at": "2026-12-30T16:55:00+00:00",
  "files_indexed": 4,
  "files_updated": 0,
  "files_deleted": 0,
  "files_skipped": 0,
  "files_failed": 0,
  "total_documents": 4,
  "total_chunks": 28,
  "total_vectors": 28,
  "errors": []
}
```

### Sample `POST /ask` Questions & Responses

**Grounded question:**
```json
// Request
{ "query": "What is our refund policy?" }

// Response
{
  "answer": "Customers may request a full refund within 30 days of purchase.",
  "sources": ["Refund_Policy.pdf"],
  "chunks_used": 2,
  "grounded": true
}
```

**Out-of-scope question (insufficient context refusal):**
```json
// Request
{ "query": "Who won the 1998 World Cup?" }

// Response
{
  "answer": "I could not find enough relevant information in the indexed Google Drive documents to answer your question.",
  "sources": [],
  "chunks_used": 0,
  "grounded": false
}
```

## Running Tests

```bash
./venv/bin/pytest -v
```

The test suite covers chunking, embeddings, SQLite metadata, FAISS vector store, document extraction (including DOCX tables, empty/scanned/corrupted PDFs), full & incremental Google Drive sync, RAG retrieval, Ollama error handling, and FastAPI endpoints.

## Limitations & Known Issues

- **Scanned / Image-Only PDFs**: Text extraction uses PyMuPDF without OCR; scanned PDFs without embedded text raise a validation error and are marked `failed` without halting the rest of the sync.
- **Single-User OAuth Token**: Credentials are stored locally in `data/token.json` (`0600` permissions on POSIX).
- **Local Model Inference**: Answer generation latency depends on local hardware running Ollama `llama3.2:3b`.
