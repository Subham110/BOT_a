# Legal, Banking & Finance Multi-Agent RAG System

Production-grade chat-based RAG platform with Multi-Agent LangGraph orchestration (**Legal**, **Banking**, **Finance**, **Search**, **Deep Agent**, **Critic/Verifier**, **Suggestion Agent**), **Human-in-the-Loop (HITL)** checkpoints, and **3-tier Qdrant Long-Term Memory**.

---

## Tech Stack
- **Frontend**: React 18, TypeScript, Tailwind CSS, Vite, Zustand
- **Backend**: FastAPI (async), LangChain, LangGraph
- **LLM (Strict)**: **Groq only** via `langchain-groq` (`GROQ_MODEL_MAIN`, `GROQ_MODEL_FAST`, `GROQ_MODEL_VISION`)
- **Local Embeddings & Reranking**: `fastembed` (`BAAI/bge-small-en-v1.5`, `Qdrant/bm25`, `Xenova/ms-marco-MiniLM-L-6-v2`) — zero external embedding APIs
- **Vector DB**: Qdrant (`knowledge_chunks` hybrid dense+sparse RRF collection & `long_term_memory` collection)
- **Cache & Checkpointer**: Redis (`emb:*`, `rag:*`, `web:*` caches, sliding-window rate limiting, stream cancellation flags, and `AsyncPlainRedisSaver` LangGraph checkpointer)
- **Relational Store**: Async SQLite (`SQLAlchemy 2.0 + aiosqlite`) for Projects, Chats, Messages, File statuses, and Settings
- **Web Search**: DuckDuckGo (`ddgs`) or Tavily (`tavily-python`), switchable via `WEB_SEARCH_PROVIDER`
- **Infra**: Docker Compose (`frontend`, `backend`, `qdrant`, `redis`)

---

## Architecture Highlights
- **Ingestion Pipeline**: Magic-byte + ZIP-bomb validation, PyMuPDF (page-aware PDF), `python-docx` (headings + tables), `openpyxl` (sheet-aware XLSX), Groq Vision OCR (PNG/JPG), prompt-injection scanning (`<untrusted_document>` isolation), recursive chunking, and background status tracking (`queued` / `processing` / `ready` / `failed`).
- **Agent Harness & Guardrails**: Central Pydantic-typed tool registry (`search_knowledge_base`, `web_search`, SSRF-safe `read_web_page`, deterministic `compute_financial_ratio`), step/timeout budgets, loop guards, exponential backoff retries, PII masking, and structured JSON logging.
- **Human-in-the-Loop (HITL)**: LangGraph `interrupt()` and `Command(resume=...)` pause and surface an inline **Approval Card** (`Approve` / `Edit` / `Reject`) for:
  1. Sensitive/confidential web searches
  2. Long-term memory write/overwrite confirmation
  3. High-stakes legal/financial recommendations or generated documents
  4. Low retrieval confidence or conflicting sources
- **Memory System**: Short-term Redis checkpointing with automatic conversation compaction, plus Qdrant `semantic` / `episodic` / `procedural` memories scoped by `(user_id, project_id)` with PII scrubbing (never storing government IDs, Luhn-valid cards, or account numbers), deduplication/merging, and UI controls (`View`, `Edit`, `Delete`, `Forget this`, `Forget All`).
- **Structured UI Blocks**: `summary`, `bullets`, `table` (with **Copy** and **Export CSV**), `comparison` (side-by-side pros/cons/verdict), `steps`, `citations`, `suggestions` (clickable chips), `confidence`, and `disclaimer`.

---

## Quickstart

1. **Create `.env` from `.env.example`** and add your `GROQ_API_KEY`:
   ```bash
   cp .env.example .env
   ```
   *(Optional)* Set `WEB_SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY=...` if you prefer Tavily over DuckDuckGo.

2. **Start all 4 containers**:
   ```bash
   docker compose up -d --build
   ```
   > **Windows Docker Desktop note**: If BuildKit reports a registry TLS error while pulling metadata, run with classic builder:
   > ```powershell
   > $env:DOCKER_BUILDKIT=0; $env:COMPOSE_DOCKER_CLI_BUILD=0; docker compose up -d --build
   > ```

3. **Seed the Demo Dataset** (Legal PDF, Banking DOCX, Finance multi-sheet XLSX):
   ```bash
   docker compose exec backend python -m app.seed_demo
   ```

4. **Open the App**:
   - **Frontend UI**: http://localhost:5173
   - **Backend Swagger Docs**: http://localhost:8000/docs
   - **Backend Health**: http://localhost:8000/health
   - **Qdrant Dashboard**: http://localhost:6333/dashboard

---

## Environment Variables (`.env.example`)
| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | — | Required Groq API key |
| `GROQ_MODEL_MAIN` | `llama-3.3-70b-versatile` | Specialist synthesis & Deep Agent |
| `GROQ_MODEL_FAST` | `llama-3.1-8b-instant` | Supervisor router, Critic, Suggestion, Title, Memory |
| `GROQ_MODEL_VISION` | `meta-llama/llama-4-scout-17b-16e-instruct` | Image OCR & visual description |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local dense embedding model |
| `SPARSE_EMBEDDING_MODEL` | `Qdrant/bm25` | Local sparse BM25 model |
| `RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Local cross-encoder reranker |
| `WEB_SEARCH_PROVIDER` | `duckduckgo` | `duckduckgo` or `tavily` |
| `TAVILY_API_KEY` | — | Required only when `WEB_SEARCH_PROVIDER=tavily` |
| `BOT_DEFAULT_NAME` | `BOT` | Default AI display name (editable in Settings) |

---

## Running Tests & CI

- **Backend Unit Tests (fast, mocked external APIs)**:
  ```bash
  docker compose exec -T backend pytest -m "not integration" -v
  ```
- **Backend Live-Service Integration Tests (real Redis + Qdrant + SQLite)**:
  ```bash
  docker compose exec -T backend pytest -m integration -v
  ```
- **Frontend Unit Tests & Production Build**:
  ```bash
  cd frontend && npm test && npm run build
  ```
- **GitHub Actions CI (`.github/workflows/ci.yml`)**: Automatically runs `backend-unit`, `frontend-unit-and-build`, `integration-services` (with `redis:7.4-alpine` + `qdrant/qdrant:v1.13.4` service containers), and `docker-compose-smoke` on every push/PR to `main`.

---

## API Overview
- `GET /health` — SQLite, Redis, and Qdrant health status
- `GET/PATCH /settings` — Configurable Bot name, theme, and memory confirmation toggle
- `POST/GET/PATCH/DELETE /projects`, `POST /projects/{id}/rag/search`
- `POST/GET /projects/{id}/chats`, `PATCH/DELETE /chats/{id}`, `GET/POST /chats/{id}/messages`
- `POST /projects/{id}/files`, `GET /projects/{id}/files`, `GET /files/{id}/status`, `DELETE /files/{id}`
- `POST /chats/{id}/stream` (SSE: `agent_event`, `token`, `block`, `interrupt`, `title_updated`, `done`, `error`)
- `POST /chats/{id}/resume` (HITL `approve` / `edit` / `reject` resume stream)
- `POST /chats/{id}/stop` (Aborts active stream cleanly)
- `GET/PATCH/DELETE /memory`, `POST /memory/forget`
- `POST /voice/transcribe` (Odia / Hindi / English / multi-language speech-to-text via Groq Whisper filled directly in the spoken language; zero audio persisted)

---

## Voice Input (Direct Spoken Language → Chat Box)
- **Models & Tuning Env Vars** (set in `.env`, see `.env.example`):
  - `GROQ_MODEL_STT=whisper-large-v3`
  - `VOICE_MAX_SECONDS=60`
  - `VOICE_MAX_MB=10`
  - `VOICE_RATE_LIMIT_PER_MIN=20`
  - `VOICE_CONFIDENCE_THRESHOLD=0.55`
- **Privacy**: Audio clips are processed strictly in memory and never stored in Qdrant, Redis, SQLite, or on disk. Only the short-lived (5-minute) JSON result cache is stored by audio SHA-256 hash.
- **TODO (Odia STT Quality)**: Groq's Whisper (`whisper-large-v3`) supports Hindi and English reliably, while Odia (`or`) is not on Whisper's official language list (`language="or"` returns HTTP 400 from Groq). Odia queries auto-detect without forcing a wrong code, fill directly into the chat box without translation, and show a review warning (`needs_review=true`). Swap `GROQ_MODEL_STT` in `.env` when Groq offers an improved Odia-capable speech model.

---

## Deploy to Docker Hub (`oneai110`, v`1.0.0`)

`.dockerignore` files in `backend/` and `frontend/` ensure `.env`, `node_modules`, `.venv`, `data/`, and `uploads/` are **never** baked into the images.

1. **Log in to Docker Hub**:
   ```powershell
   docker login
   ```
2. **Build and tag version `1.0.0` (and `latest`)**:
   > On Windows, if BuildKit hits a TLS certificate error when pulling base images, disable BuildKit in the current PowerShell window first:
   > ```powershell
   > $env:DOCKER_BUILDKIT=0
   > $env:COMPOSE_DOCKER_CLI_BUILD=0
   > ```
   ```powershell
   docker build -t oneai110/bot-a-backend:1.0.0 -t oneai110/bot-a-backend:latest ./backend
   docker build -t oneai110/bot-a-frontend:1.0.0 -t oneai110/bot-a-frontend:latest ./frontend
   ```
   *(Optional multi-arch build for both `amd64` PCs/servers and Apple Silicon `arm64` Macs:)*
   ```powershell
   docker buildx create --use --name bot-builder
   docker buildx build --platform linux/amd64,linux/arm64 -t oneai110/bot-a-backend:1.0.0 -t oneai110/bot-a-backend:latest --push ./backend
   docker buildx build --platform linux/amd64,linux/arm64 -t oneai110/bot-a-frontend:1.0.0 -t oneai110/bot-a-frontend:latest --push ./frontend
   ```
3. **Push to Docker Hub**:
   ```powershell
   docker push oneai110/bot-a-backend:1.0.0
   docker push oneai110/bot-a-backend:latest
   docker push oneai110/bot-a-frontend:1.0.0
   docker push oneai110/bot-a-frontend:latest
   ```
4. **Verify visibility**: On `hub.docker.com`, open `oneai110/bot-a-backend` and `oneai110/bot-a-frontend` → **Settings** → confirm both repositories are **Public**.

---

## How Another Person Runs the Container

External users do **not** need the source code or any local bind mounts:

1. Download `docker-compose.hub.yml` and `.env.example` into a new folder, and copy `.env.example` to `.env`:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Open `.env` and set their own Groq API key (optional: change `BOT_A_VERSION=1.0.0`):
   ```env
   GROQ_API_KEY=gsk_your_real_groq_key_here
   ```
3. Pull and start all 4 containers:
   ```powershell
   docker compose -f docker-compose.hub.yml pull
   docker compose -f docker-compose.hub.yml up -d
   ```
4. Open the app at `http://localhost:5173` (Backend API & health at `http://localhost:8000/health`).

To stop later:
```powershell
docker compose -f docker-compose.hub.yml down
```
