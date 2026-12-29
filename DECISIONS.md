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
- **Trade-off:** Default max sequence length is 256 tokens, so very long functions may have their tail truncated during embedding (chunking by method/function and keeping `MAX_CHUNK_LINES=120` reduces this). Retrieval quality on code identifiers was measured in Phase 2 against keyword and hybrid search (see Section 11 for the recorded benchmark).
- **Docs checked:** `https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2`, `https://sbert.net`

### 3. Database & Vector Index
- **Choice:** PostgreSQL 17 with `pgvector` (`pgvector/pgvector:pg17` via Docker Compose), accessed using `psycopg` v3 + `psycopg-pool` + `pgvector.psycopg.register_vector`.
- **Index:** HNSW with `vector_cosine_ops` queried with the cosine distance operator `<=>`.
- **Why plain SQL + `psycopg` instead of SQLAlchemy ORM?** Fewer abstractions, explicit parameterized SQL queries, and simple numbered migration files (`migrations/001_init.sql` through `007_overview_and_cleanup.sql`) that a fresher can explain line by line.
- **Trade-off:** HNSW uses more memory and slightly slower inserts than no index, and returns approximate nearest neighbors. For small repos, exact scan would also work, but HNSW mirrors real production setups.
- **Docs checked:** Docker Hub `pgvector/pgvector`, `pgvector-python` / `psycopg` v3 documentation.

### 4. AST Chunking (`tree-sitter`)
- **Choice:** `tree-sitter` + `tree-sitter-python` + `tree-sitter-java` using the modern `Language(grammar.language())` and `Parser(language)` API.
- **Why?** Chunks code at real syntax boundaries (classes, functions, methods, constructors) instead of arbitrary character windows, preserving accurate `start_line` and `end_line` numbers for commit-pinned citations.
- **Trade-off:** Only Python and Java source files are AST-chunked. Overview docs and configs (`README*`, `requirements*.txt`, `pyproject.toml`, `package.json`, `pom.xml`, `build.gradle`, `Dockerfile`, `docker-compose.yml`) are indexed as line-window `document` chunks so Ask can answer general project questions. Other files and all `.env` / `.env.*` files are skipped.

### 5. Web API & UI
- **Choice:** `fastapi` + `pydantic` + `pydantic-settings` + `uvicorn` for the backend; `streamlit` for the thin UI client.
- **Why?** FastAPI gives typed request/response validation and automatic OpenAPI docs (`/docs`). Streamlit lets us ship a clean Python UI without introducing Node/React.

### 6. Dependency Pinning
- Exact installed runtime versions tested on Python 3.13.5 are pinned in `requirements.txt`, and dev/test dependencies (`pytest`, `pyyaml`) are pinned in `requirements-dev.txt` (which includes `-r requirements.txt`).

## Phase 2 — Evaluate

### 7. PostgreSQL Full-Text Search & RRF Hybrid Fusion
- **Choice:** Generated `search_tsv` column using `to_tsvector('simple', regexp_replace(..., '[^a-zA-Z0-9]+', ' ', 'g'))` + GIN index (`migrations/002_fts_and_eval.sql`), queried via `to_tsquery('simple', 'term1 | term2 | ...')` and ranked with `ts_rank_cd`.
- **Why `'simple'` instead of `'english'`?** Code identifiers (`compute_tax`, `OrderService`, `hmac`) get mangled by English stemming; replacing non-alphanumeric punctuation with spaces and using `'simple'` preserves exact identifier tokens.
- **Hybrid Fusion:** Reciprocal Rank Fusion (`sum(1 / (k + rank))`, default `k=60`) combines vector and keyword ranks without fragile score normalization between cosine similarity (`[-1, 1]`) and `ts_rank_cd` (unbounded positive float).
- **No fabricated metrics:** When `run_generation=False` (or when no `LLMClient` is run), `citation_accuracy`, `faithfulness_score`, and `abstention_accuracy` are stored as `NULL` rather than fake numbers.
- **Rate limits, per-question persistence & resumability (Fix 7):** Groq docs (`https://console.groq.com/docs/rate-limits`) confirm HTTP `429` responses include a `retry-after` header in seconds. `GroqClient` retries `429` respecting `retry-after` (or exponential backoff + jitter) up to `GROQ_MAX_RETRIES`, and stops immediately without sleeping if `retry-after > GROQ_MAX_RETRY_WAIT_SECONDS` (raising `LLMRateLimitError`). Long runs execute via `python -m app.evaluation.cli`, commit `eval_results` after every question (`migrations/005_eval_resumability.sql`), never count failed calls in scores, support `--resume-run-id`, and compare modes strictly on questions completed by all three modes (`compare` subcommand).
- **Eval HTTP endpoints (Removed):** `POST /repos/{repo_id}/eval` and `GET /repos/{repo_id}/eval` were removed during product simplification; the offline CLI (`app/evaluation/cli.py`) remains for measuring retrieval accuracy.

## Phase 3 — Scan

### 8. Semgrep & Gitleaks (Own Configs Only)
- **Semgrep flags:** `semgrep scan --config scanner_configs/semgrep_rules.yml --json --metrics=off --disable-nosem --no-git-ignore --quiet <repo_dir>`. Ignores target repo `.semgrep.yml` and inline `# nosem` suppressions.
- **Semgrep ignore handling (Fix 2):** RepoViva removes all `.semgrepignore` and `.gitleaksignore` files inside the temporary clone only, then writes `scanner_configs/semgrepignore` (containing only `.git/`) at the clone root. Under Semgrepignore v2 docs, a project-root `.semgrepignore` replaces Semgrep's internal default template, so `!` negations aren't needed — and keeping only `.git/` prevents a malicious repo from hiding vulnerabilities in `tests/`, `node_modules/`, or `.venv/`.
- **Semgrep `extra.lines` on CE (Fix 8):** Semgrep changelog `1.101.0` (2024-12-18) renamed OSS to Semgrep Community Edition (CE) and documented that certain JSON fields require login; confirmed live on `semgrep/semgrep:latest` (`1.189.0`) that `extra.lines` returns `"requires login"`. RepoViva reads `start_line..end_line` directly from the cloned file after checking `is_safe_relative_path()` and masking full-file PEM private key blocks first (preserving line numbers) plus regex masking.
- **Semgrep rule validation (Fix 1):** `repoviva-py-yaml-unsafe-load` wraps `pattern` and `pattern-not` inside `patterns:`. Verified with `semgrep --validate --metrics=off --config /src/semgrep_rules.yml` (`12 rule(s)`, `0 error(s)`).
- **Gitleaks flags & defaults (Fixes 2 & 3):** `gitleaks dir <repo_dir> --config scanner_configs/gitleaks.toml --report-format json --report-path <temp_outside_repo> --exit-code 0 --ignore-gitleaks-allow --no-banner --no-color` (modern Gitleaks split `dir` from `git`, so no `--no-git` flag is needed; `--ignore-gitleaks-allow` disables inline `# gitleaks:allow`). `scanner_configs/gitleaks.toml` sets `[extend] useDefault = true` while keeping RepoViva's 8 custom rules (verified live on Gitleaks `v8.30.1`: matched both default `github-pat` and custom `github-token`).
- **Pinned-commit scan & Git symlinks (Fixes 4 & 9):** `/repos/{id}/scan` fetches and checks out the exact indexed `commit_sha` (enforcing live `max_repo_bytes` and `clone_timeout_seconds` limits via `_run_monitored_git`), failing with `CloneError` if unavailable. `list_git_symlink_paths()` runs `git ls-files -s -z` to catch mode `120000` symlinks that `core.symlinks=false` checks out as plain text files.
- **Secret redaction:** Reported `Secret` values from Gitleaks are replaced with `[REDACTED]` and then run through `mask_secrets()` before DB storage or LLM explanation calls.
- **Docs checked:** `https://semgrep.dev/docs/cli-reference`, `https://semgrep.dev/docs/ignoring-files-folders-code`, Semgrep `1.101.0` changelog on GitHub, `https://github.com/gitleaks/gitleaks` (v8.19+ `gitleaks dir`, `--ignore-gitleaks-allow`, `[extend] useDefault = true`).
- **Scanner runtime:** Verified live via Docker images `semgrep/semgrep:latest` (`1.189.0`) and `ghcr.io/gitleaks/gitleaks:latest` (`v8.30.1`); both are installed inside RepoViva's `Dockerfile` so Docker Compose supports scanning out of the box. On hosts without native binaries (such as Streamlit Community Cloud), the API returns `status="unavailable"` and the UI disables scanning with Docker instructions when both binaries are missing.
- **Latest findings per scanner:** `GET /repos/{id}/scans` returns only the latest scan's findings per scanner (`DISTINCT ON (scanner)`).

## Phase 4 — Quiz

### 9. Strict Citation Verification for MCQs
- **Choice:** Every generated question is validated independently with Pydantic (`app/quiz/validator.py`) against exact `A/B/C/D` distinct options, a `cited_chunk_id` that appeared in the retrieved chunks, AND a verbatim `evidence_quote` (normalized whitespace/case) inside that chunk's content.
- **Why?** An LLM can write plausible-sounding MCQs about code that doesn't exist. Storing rejected questions alongside explicit `rejection_reason` values makes quality auditable instead of silently hiding failures.
- **Blind second support check (Fix 5):** Passing the verbatim quote check isn't enough (e.g., `"return"` literally appears inside `add()`). `verify_quiz_answer_support()` asks the LLM *blindly* — without showing the marked `correct_option` or explanation — which options the chunk directly supports. A question is accepted **only** if the returned list is exactly `[correct_option]`; any mismatch, ambiguity, empty/invalid JSON, or `LLMError` rejects it.

- **Why `scikit-learn==1.10.0` stays in `requirements.txt`:** The Phase 5 query router was removed when simplifying RepoViva to Ask, Security Scan, and Quiz, but `pip show scikit-learn` confirms it is required directly by `sentence-transformers`.
- **UI simplification:** `app/ui/app.py` exposes only Ask (always hybrid search, plus trimmed overview docs and file tree capped so prompt + `MAX_COMPLETION_TOKENS` stays under 8,000 tokens), Security Scan, and Quiz (1–5 questions, accepted only, answers hidden until selected). It keeps only the current session's indexed repository in `st.session_state["active_repo"]` (no shared repo dropdown across devices), adds a **Try an example repo** button, shows plain-English notices/spinners and a friendly `"Free limit reached. Please try again later."` message on HTTP `429`, and caches `GET` calls with `@st.cache_data(ttl=60)`. Code graph and eval HTTP endpoints were removed; only the evaluation CLI (`python -m app.evaluation.cli`) remains.
- **Extended secret masking:** `app/security.py` also redacts unquoted YAML and `.properties` secrets, Dockerfile `ENV` (both `KEY=value` and `KEY value`), XML password/secret/token tags, Gradle DSL literals, and credentials inside database connection URLs while preserving normal code and placeholders.

## Phase 6 — Code Graph (Removed)

### 11. PostgreSQL `code_edges` & Graph-Expanded Retrieval — Removed
- **Status:** **Removed** in `migrations/007_overview_and_cleanup.sql` and follow-up cleanup (`code_edges` table dropped; `app/indexing/graph.py`, `app/retrieval/graph.py`, `hybrid_graph` mode, and `GET /repos/{repo_id}/graph` removed; historical `hybrid_graph` rows normalized to `hybrid`). Leftover Phase 5 router columns (`router_method`, `predicted_intent`, `router_confidence`) were also dropped from `query_logs`.
- **Previous choice (historical):** Reused `tree-sitter` (Python & Java) to extract `calls` and `inherits` edges during indexing and store them in PostgreSQL (`migrations/006_code_graph.sql`), resolving targets conservatively (prefer exact/same-file; leave ambiguous cross-file targets `NULL`).
- **Previous expansion (`hybrid_graph`, removed):** Started from hybrid RRF seeds (`top_k - 1` when `top_k >= 3`), added 1-hop incoming/outgoing resolved neighbors scored at `parent_score * 0.35`, backfilled from hybrid if fewer than `top_k`, and returned `top_k` total so comparisons stayed apples-to-apples.
- **Honest measured comparison (`eval_data/sample_repo`, `all-MiniLM-L6-v2`, 40/40 completed, retrieval-only):**
  - `sample_repo`: 5 files, 28 chunks, 35 edges (5 resolved in-repo).
  - `vector`: Recall@5 `0.9688`, MRR `0.8724`, avg latency `25.50 ms`
  - `keyword`: Recall@5 `0.9375`, MRR `0.7552`, avg latency `4.65 ms`
  - `hybrid`: Recall@5 `0.9688`, MRR `0.8672`, avg latency `28.23 ms`
  - `hybrid_graph`: Recall@5 `0.9688`, MRR `0.8672`, avg latency `34.92 ms`
- **Conclusion:** Graph expansion did **not** improve Recall@5 or MRR on this small 5-file repo and added `+6.69 ms` latency, so it was later removed along with `/graph` to keep the codebase focused on Ask, Security Scan, and Quiz.

## Phase 7 — Ship

### 12. Rate Limiting, Containerization, Cloud Hosting & CI
- **Rate Limiter:** Pure-Python thread-safe in-memory sliding window (`app/api/rate_limit.py`, default 60 req/60s, returns HTTP `429` + `Retry-After`, skips `/health`). Keys by client IP externally and by `ip:X-Session-ID` on loopback so Streamlit browser sessions do not share one bucket without allowing external clients to spoof headers. Avoids adding Redis for a single-app deployment; trade-off is per-process state.
- **Optional UI Password Gate:** `APP_PASSWORD` (read from env or Streamlit secrets; empty disables it) checked with `hmac.compare_digest`.
- **Docker:** Non-root `python:3.13-slim` image with `git`, `semgrep==1.189.0`, Gitleaks `v8.30.1`, and CPU-only `torch==2.16.0` (avoids ~2–3 GB of unused NVIDIA CUDA wheels) installed (`Dockerfile`), plus full `db` + `api` + `ui` stack sharing one `repoviva-app:local` image (`docker-compose.yml`).
- **Live deployment (Streamlit Community Cloud + Neon):** Deployed at https://repoviva.streamlit.app/. `streamlit_app.py` copies `st.secrets` into `os.environ`, starts FastAPI in a cached background thread, polls `/health` only once until it passes (clearing the cache on failure so users can retry), and passes `ConnectionPool.check_connection` in `app/db.py` to recover after Neon suspends.
- **Cleanup:** Removed unused `Settings.api_base_url` (the UI reads `API_BASE_URL` directly) and `.devcontainer/`. Kept `scikit-learn==1.10.0` because `sentence-transformers` requires it directly.
- **CI:** `.github/workflows/ci.yml` installs `requirements-dev.txt`, runs `compileall`, full `pytest -v` with `pgvector/pgvector:pg17` (`RUN_DB_TESTS=1`), `semgrep --validate`, and `gitleaks.toml` validation.
