# Technical Decisions Log (RepoViva)

This file records verified library/model decisions, official sources checked, and trade-offs.

## Phase 1 — Ask

### 1. LLM Provider & Default Model (Groq)
- **Choice:** Groq Chat Completions API (`https://api.groq.com/openai/v1/chat/completions`) behind a small `LLMClient` protocol (`app/llm/base.py`), called with `httpx`.
- **Default model env var:** `GROQ_MODEL=openai/gpt-oss-20b`
- **Why not `llama-3.3-70b-versatile`?** When checking Groq's current docs before coding (Dec 2026), `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` are no longer on the free self-serve developer tier (moved to Enterprise). On the Free Plan, Groq lists `openai/gpt-oss-20b` and `openai/gpt-oss-120b` (10 RPM, 100 RPD, 8,000 TPM, 200,000 TPD). Always verify live access under **Limits** / **Supported Models** in the Groq Console because Groq rotates models over time.
- **Why `openai/gpt-oss-20b` as default?** Lower latency than `120b` while staying on the free tier. Because it is configured via `GROQ_MODEL`, switching to `openai/gpt-oss-120b` or `qwen/qwen3.8-27b` requires only an env var change.
- **Why `httpx` instead of the `groq` SDK or LangChain?** Fewer dependencies, zero framework magic, and every HTTP request/timeout/error path is easy to read and explain in an interview.
- **Docs checked:** `https://console.groq.com/docs/models`, `https://console.groq.com/docs/rate-limits`

### 1b. Groq JSON Mode & Output Errors (Phase 1 Bug Fix)
- **Choice:** Pass `json_mode=True` for Q&A calls so `GroqClient` sets `response_format: {"type": "json_object"}`.
- **Docs checked:** `https://console.groq.com/docs/structured-outputs` — `openai/gpt-oss-20b` (and `openai/gpt-oss-120b`) support both `{"type": "json_object"}` (guarantees valid JSON object across Groq chat models when prompt mentions JSON) and strict `{"type": "json_schema", "json_schema": {..., "strict": true}}`.
- **Why `json_object` instead of `json_schema`?** Wider compatibility if `GROQ_MODEL` is swapped to another Groq model (e.g., `qwen/qwen3.8-27b`), paired with Pydantic validation on the response. Empty or malformed LLM output now logs a warning (with masked snippet) and raises `LLMOutputError` (HTTP 502) instead of silently pretending `"I don't know"`.

### 2. Local Embeddings
- **Choice:** `sentence-transformers` with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- **Why?** Runs 100% locally on CPU, small (~80 MB, ~22.7M parameters), no API key, no repo code leaves the machine during indexing.
- **Trade-off:** Default max sequence length is 256 tokens, so very long functions may have their tail truncated during embedding (chunking by method/function and keeping `MAX_CHUNK_LINES=120` reduces this). Retrieval quality on code identifiers will be measured in Phase 2 against keyword and hybrid search.
- **Docs checked:** `https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2`, `https://sbert.net`

### 3. Database & Vector Index
- **Choice:** PostgreSQL 17 with `pgvector` (`pgvector/pgvector:pg17` via Docker Compose), accessed using `psycopg` v3 + `psycopg-pool` + `pgvector.psycopg.register_vector`.
- **Index:** HNSW with `vector_cosine_ops` queried with the cosine distance operator `<=>`.
- **Why plain SQL + `psycopg` instead of SQLAlchemy ORM?** Fewer abstractions, explicit parameterized SQL queries, and simple numbered migration files (`migrations/001_init.sql`) that a fresher can explain line by line.
- **Trade-off:** HNSW uses more memory and slightly slower inserts than no index, and returns approximate nearest neighbors. For small repos in Phase 1, exact scan would also work, but HNSW mirrors real production setups.
- **Docs checked:** Docker Hub `pgvector/pgvector`, `pgvector-python` / `psycopg` v3 documentation.

### 4. AST Chunking (`tree-sitter`)
- **Choice:** `tree-sitter` + `tree-sitter-python` + `tree-sitter-java` using the modern `Language(grammar.language())` and `Parser(language)` API.
- **Why?** Chunks code at real syntax boundaries (classes, functions, methods, constructors) instead of arbitrary character windows, preserving accurate `start_line` and `end_line` numbers for commit-pinned citations.
- **Trade-off:** Only Python and Java are supported in Phase 1; other languages are intentionally skipped.

### 5. Web API & UI
- **Choice:** `fastapi` + `pydantic` + `pydantic-settings` + `uvicorn` for the backend; `streamlit` for the thin UI client.
- **Why?** FastAPI gives typed request/response validation and automatic OpenAPI docs (`/docs`). Streamlit lets us ship a clean Python UI without introducing Node/React.

### 6. Dependency Pinning
- Exact installed versions tested on Python 3.13.5 are pinned in `requirements.txt` (updated after verifying installation).
