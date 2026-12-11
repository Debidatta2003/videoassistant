# TubeMind — YouTube RAG Web Application

Full-stack Retrieval-Augmented Generation (RAG) web application for asking grounded questions about any YouTube video transcript with timestamped source citations. Built with **React + Vite + Tailwind CSS** on the frontend and **FastAPI** on the backend, configured as a Vercel-ready monorepo.

## Architecture & Vercel Serverless Optimizations

Refactored from the original notebook pipeline (`ChatGroq` + `all-MiniLM-L6-v2` + `RecursiveCharacterTextSplitter(1000, 200)` + grounded prompt) for serverless production:

- **Vercel-Safe Hugging Face Embeddings (Zero `torch` / `sentence-transformers`):** Runs Hugging Face `sentence-transformers/all-MiniLM-L6-v2` via lightweight `onnxruntime` + `tokenizers` (`HF_EMBEDDING_MODE=onnx`, caching the 22 MB quantized ONNX model in `/tmp` with zero inference credit limits), or optionally via Hugging Face Inference API (`HF_EMBEDDING_MODE=api`).
- **Stateless-Safe NumPy Vector Index:** Replaces `faiss-cpu` with compact JSON-serialized L2-normalized vectors and NumPy cosine similarity, cached in-memory + `/tmp` with optional **Upstash Redis / Vercel KV** persistence and transparent cold-start auto-reindexing on `/api/ask`.
- **Timestamped Source Citations:** Preserves `youtube-transcript-api` snippet timestamps (`start`, `duration`) during chunking so answers include clickable `MM:SS` chips that jump the embedded YouTube player.
- **SSE Token Streaming:** `POST /api/ask` supports live Server-Sent Events (`stream: true`) as well as standard JSON responses (`stream: false`).

## Project Structure

```text
videoassistant/
├── api/
│   ├── index.py                # Vercel FastAPI entrypoint
│   └── _app/                   # Internal backend modules (config, youtube, embeddings, vector_store, rag)
├── frontend/                   # React + TypeScript + Vite + Tailwind CSS SPA
├── tests/                      # FastAPI & RAG unit/integration tests
├── requirements.txt            # Root Python dependencies for Vercel
├── requirements-dev.txt        # Local development & pytest dependencies
├── .env.example                # Environment variable template
└── vercel.json                 # Vercel build, routing, and maxDuration config
```

## Environment Variables

Copy `.env.example` to `.env` in the repository root and configure your keys:

| Variable | Required | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | **Yes** | Groq API key for `ChatGroq` LLM responses |
| `GROQ_MODEL` | No | Groq model name (default: `openai/gpt-oss-120b`) |
| `HF_EMBEDDING_MODE` | No | `onnx` (default, zero HF credits required) or `api` (HF Inference Router) |
| `HF_EMBEDDING_MODEL` | No | Hugging Face model repo (default: `sentence-transformers/all-MiniLM-L6-v2`) |
| `HF_TOKEN` / `HF_API_KEY` | Optional (`onnx`) / **Yes** (`api`) | Hugging Face token for Hub downloads or `api` mode |
| `ALLOWED_ORIGINS` | No | Comma-separated CORS origins (default: `*`) |
| `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN` | Optional | Persistent vector cache across Vercel cold starts |
| `YTT_PROXY_HTTP` / `YTT_PROXY_HTTPS` / `WEBSHARE_PROXY_*` | Optional | Proxy settings if YouTube blocks cloud server IPs |

## Local Development

### 1. Backend (FastAPI)

```bash
# Using uv (recommended) or python -m venv .venv
uv venv
.venv\Scripts\activate        # Windows PowerShell (or `source .venv/bin/activate` on macOS/Linux)
uv pip install -r requirements-dev.txt

# Copy and edit environment variables
copy .env.example .env

# Run FastAPI locally on port 8000
uvicorn api.index:app --reload --port 8000
```

### 2. Frontend (React + Vite)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000` with zero hardcoded `localhost` URLs in application source code.

### 3. Run Tests & Production Build

```bash
# Backend unit/integration tests
pytest

# Frontend TypeScript check + production build
cd frontend && npm run build
```

## Deploying to Vercel

1. Push this repository to GitHub / GitLab / Bitbucket.
2. Import the repository in the [Vercel Dashboard](https://vercel.com/new) (leave **Root Directory** as `.`). Vercel automatically reads `vercel.json` and root `requirements.txt`.
3. Add your Environment Variables in **Project Settings -> Environment Variables**:
   - `GROQ_API_KEY`
   - `HF_TOKEN` (or `HF_API_KEY`, or `GOOGLE_API_KEY`)
   - Optional: `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN`, and proxy vars if needed.
4. Click **Deploy**.
   - `/api/*` routes to `api/index.py` (with `maxDuration: 60` seconds configured in `vercel.json`).
   - All other routes serve the Vite SPA from `frontend/dist`.
