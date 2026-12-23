# RepoViva

Paste a public GitHub repository URL (`https://github.com/owner/repo`), then:
- **Ask** grounded questions about Python and Java code with commit-pinned citations (or honest `"I don't know"` abstention).
- **Evaluate** retrieval modes (`vector`, `keyword`, `hybrid`, `hybrid_graph`) on a versioned 40-question dataset.
- **Scan** the exact indexed commit using **Semgrep** and **Gitleaks** with RepoViva's own rulesets — keeping deterministic scanner facts strictly separate from AI explanations.
- **Quiz** yourself with Pydantic-validated MCQs verified by a blind second LLM support check.
- **Route** user prompts with the measured winner between rule-based and ML (`scikit-learn`) routers.
- **Inspect** AST-extracted call and inheritance edges stored in PostgreSQL (`code_edges`).

Built as **one modular application** — no microservices, no LangChain, no Redis, and no unnecessary abstractions.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (app/ui/app.py)"] -->|HTTP JSON| API["FastAPI + Rate Limiter (app/api/)"]
    API --> SEC["Security Guards (URL, SSRF, Secret Masking)"]
    API --> ING["Safe Ingestion (Shallow Clone + Mode 120000 Skip)"]
    ING --> IDX["Indexing (tree-sitter Chunks + Call Edges + Local MiniLM)"]
    IDX --> DB[("PostgreSQL 17 + pgvector + FTS")]
    API --> RET["Retrieval (Vector, Keyword, RRF Hybrid, Graph)"]
    RET --> DB
    API --> LLM["LLMClient Protocol (Groq + 429 Retry-After)"]
    API --> SCAN["Scanners (Semgrep & Gitleaks, Own Configs Only)"]
    API --> QUIZ["Quiz (Pydantic + Quote + Blind LLM Check)"]
    API --> RTR["Router (Rule vs ML Winner: Rule)"]
    CLI["Eval CLI (app/evaluation/cli.py)"] --> DB
    CLI --> LLM
```

### Indexing & Ask Flow

```mermaid
sequenceDiagram
    participant U as User (Streamlit)
    participant A as FastAPI API
    participant G as GitHub (HTTPS)
    participant D as PostgreSQL (pgvector + FTS)
    participant L as Groq LLM

    U->>A: POST /repos {url}
    A->>A: Validate URL + DNS SSRF check + no-redirect HEAD
    A->>G: Shallow clone (depth 1, no submodules/LFS/symlinks, live size limit)
    A->>A: Skip mode-120000 symlinks & binaries, chunk Python/Java (full line coverage)
    A->>A: Mask secrets + embed locally (all-MiniLM-L6-v2, 384d) + extract call edges
    A->>D: Store commit_sha, code_chunks, code_edges, indexing_errors
    A-->>U: Repo summary (temp clone always deleted)

    U->>A: POST /repos/{id}/ask {question, retrieval_mode}
    A->>D: Retrieve top-k chunks (vector / keyword / hybrid / hybrid_graph)
    A->>L: Send masked chunks inside <untrusted_code_chunk> tags (json_mode=True)
    A->>A: Verify cited_chunk_ids exist in retrieved chunks (else abstain)
    A->>D: Log query, citations, latency, token usage
    A-->>U: Grounded answer + exact commit/file/line citations
```

---

## Project Structure

```text
RepoViva/
├── app/
│   ├── config.py          # Typed env settings (Pydantic Settings)
│   ├── db.py              # psycopg3 pool + plain-SQL migration runner
│   ├── security.py        # URL validation, SSRF guards, safe paths, secret masking
│   ├── ingestion/         # Hardened shallow clone, exact-SHA fetch, mode-120000 symlink skip
│   ├── indexing/          # Full-coverage tree-sitter chunker, call-edge graph, local embedder
│   ├── retrieval/         # Vector (pgvector), keyword (FTS), hybrid (RRF), hybrid_graph
│   ├── llm/               # Single LLMClient protocol + Groq adapter (429 retry) + Q&A guardrails
│   ├── scan/              # Semgrep & Gitleaks runners (own configs only) + on-demand explainer
│   ├── quiz/              # Pydantic MCQ validation + verbatim quote + blind LLM support check
│   ├── router/            # Rule-based vs scikit-learn TF-IDF+LogReg + held-out comparison
│   ├── evaluation/        # 40-question dataset loader, metrics, resumable runner, CLI
│   ├── api/               # FastAPI routes, Pydantic schemas, per-IP sliding-window rate limiter
│   └── ui/                # 6-tab Streamlit frontend
├── migrations/            # 001_init.sql .. 006_code_graph.sql
├── scanner_configs/       # semgrep_rules.yml, semgrepignore, gitleaks.toml (useDefault=true)
├── eval_data/             # sample_repo/, sample_40_questions.json, router train/test splits
├── tests/                 # unit/ and live PostgreSQL integration/ tests
├── .github/workflows/     # CI workflow (tests + live pgvector + scanner validation)
├── Dockerfile             # Non-root Python 3.13 image with git
├── docker-compose.yml     # PostgreSQL (pgvector) + API + UI
├── DECISIONS.md           # Verified docs, versions, and honest trade-offs
└── requirements.txt       # Pinned versions (Python 3.13.5)
```

---

## Security Controls

- Strict `https://github.com/owner/repo` validation (no credentials, ports, queries, fragments, or path traversal).
- SSRF protection: resolves DNS and blocks loopback/private/link-local/multicast/reserved/IPv4-mapped IPs; disables HTTP redirects.
- Hardened clone: `--depth 1 --single-branch --no-tags --no-recurse-submodules`, `GIT_LFS_SKIP_SMUDGE=1`, `core.symlinks=false`, `http.followRedirects=false`, `protocol.file.allow=never`.
- Detects and skips Git symlinks via `git ls-files -s -z` mode `120000` (even when checked out as plain text files).
- Live `max_repo_bytes` and timeout enforcement during both `git clone` and exact-commit `git fetch`.
- Guaranteed temporary directory cleanup (`try/finally`, read-only safe removal on Windows).
- Zero execution of target repository code or scripts.
- Scanners ignore repo configs: deletes `.semgrepignore`/`.gitleaksignore` inside temp clones only, applies RepoViva's `.semgrepignore` (only `.git/`), uses `--disable-nosem`, `--no-git-ignore`, and `--ignore-gitleaks-allow`.
- Secret masking before embedding, DB storage, error logging, and outbound Groq calls (including whole-file PEM private-key block masking).
- Prompt-injection delimiters (`<untrusted_code_chunk>`) + server-side citation ID verification.
- Per-IP sliding-window rate limiting returning HTTP `429` + `Retry-After` (skips `/health`).

---

## Measured Results (Honest Report)

### Retrieval Evaluation (`eval_data/sample_repo`, `all-MiniLM-L6-v2`, 40/40 questions)

| Mode | Completed | Recall@5 | MRR | Avg Latency | Citation / Faithfulness / Abstention |
|---|---:|---:|---:|---:|---|
| `vector` | 40/40 | **0.9688** | **0.8724** | 25.50 ms | Not yet run (`GROQ_API_KEY` not set) |
| `keyword` | 40/40 | 0.9375 | 0.7552 | **4.65 ms** | Not yet run (`GROQ_API_KEY` not set) |
| `hybrid` | 40/40 | **0.9688** | 0.8672 | 28.23 ms | Not yet run (`GROQ_API_KEY` not set) |
| `hybrid_graph` | 40/40 | **0.9688** | 0.8672 | 34.92 ms | Not yet run (`GROQ_API_KEY` not set) |

- **Phase 6 finding (honest):** On the 5-file sample repo (28 chunks, 35 extracted edges, 5 resolved in-repo), `hybrid_graph` did **not** beat `hybrid` (`0.9688` / `0.8672` for both) and added `+6.69 ms` latency because most questions target self-contained functions that hybrid seeds already retrieve. Re-run on larger multi-file repos to measure where call-graph expansion helps.

### Router Evaluation (`eval_data/router_test.json`, 32 disjoint held-out examples, 64 train)

| Router | Accuracy | Macro-F1 | `unsupported` Recall | Status |
|---|---:|---:|---:|---|
| `RuleBasedRouter` | **0.8125** (26/32) | **0.8150** | **0.875** | **Kept** |
| `MLRouter` (TF-IDF + LogReg) | 0.6875 (22/32) | 0.6647 | 0.250 | Rejected |

### Security Scanner Verification (Docker)

- **Semgrep `1.189.0`:** `semgrep --validate` passed (`12 rule(s), 0 error(s)`). Live scan caught unsafe `eval`, `yaml.load` (and did **not** flag `SafeLoader`), `# nosem`, and findings inside `tests/` and `node_modules/`, reading real code snippets safely from disk when CE returns `"requires login"`.
- **Gitleaks `v8.30.1`:** Live scan with `[extend] useDefault = true` caught both default `github-pat` and custom `github-token` rules even with `.gitleaksignore` and `# gitleaks:allow`, storing `[REDACTED]`.

---

## API Endpoints

| Method & Path | Phase | Purpose |
|---|---|---|
| `GET /health` | 1 | Liveness + PostgreSQL check (exempt from rate limit) |
| `POST /repos` | 1 | Validate, shallow-clone, mask, chunk, embed, extract edges |
| `GET /repos` | 1 | List indexed repositories |
| `GET /repos/{repo_id}` | 1 | Repo details, commit SHA, stats, indexing errors |
| `POST /repos/{repo_id}/ask` | 1/2/6 | Grounded Q&A (`vector`, `keyword`, `hybrid`, `hybrid_graph`) |
| `POST /repos/{repo_id}/eval` | 2/6 | Trigger evaluation run (supports `resume_run_id`) |
| `GET /repos/{repo_id}/eval` | 2 | List evaluation runs & metrics |
| `POST /repos/{repo_id}/scan` | 3 | Scan exact indexed `commit_sha` with Semgrep + Gitleaks |
| `GET /repos/{repo_id}/scans` | 3 | List scans & findings (`facts` separated from `llm_analysis`) |
| `POST /findings/{finding_id}/explain` | 3 | On-demand LLM explanation & recommendation |
| `POST /repos/{repo_id}/quizzes` | 4 | Generate, Pydantic-validate, and blindly verify MCQs |
| `GET /repos/{repo_id}/quizzes` | 4 | List saved quizzes (accepted & rejected with reasons) |
| `POST /repos/{repo_id}/route` | 5 | Classify user message with the winning router |
| `GET /repos/{repo_id}/graph` | 6 | Inspect extracted call & inheritance edges (`?symbol=`, `?chunk_id=`) |

---

## Quick Start

### Option A — Full Stack with Docker Compose
```powershell
Copy-Item .env.example .env
# Edit .env and add GROQ_API_KEY=...
docker compose up --build
```
- API docs: `http://127.0.0.1:8000/docs`
- Streamlit UI: `http://127.0.0.1:8501`

*(Note: to run `/repos/{id}/scan` against real scanners, install `semgrep` and `gitleaks` inside the runtime environment or run them via Docker images; when missing from `PATH`, scan endpoints record `status="unavailable"`.)*

### Option B — Local Python Dev (DB in Docker)
```powershell
Copy-Item .env.example .env
# Edit .env and add GROQ_API_KEY=...
docker compose up -d db
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\uvicorn.exe app.api.main:app --reload
# In a second terminal:
.\.venv\Scripts\streamlit.exe run app/ui/app.py
```

### Running Long Evaluations (Resumable CLI)
```powershell
.\.venv\Scripts\python.exe -m app.evaluation.cli run --repo-id <UUID> --mode hybrid --dataset eval_data/sample_40_questions.json --run-generation
.\.venv\Scripts\python.exe -m app.evaluation.cli compare --vector-run <V_ID> --keyword-run <K_ID> --hybrid-run <H_ID> --hybrid-graph-run <G_ID>
```

### Running Tests
```powershell
# Unit + mocked API tests
.\.venv\Scripts\python.exe -m pytest -v

# Full suite including live PostgreSQL + pgvector + FTS + code graph tests
$env:RUN_DB_TESTS="1"; .\.venv\Scripts\python.exe -m pytest -v
```

See [DECISIONS.md](DECISIONS.md) for verified library versions, official doc references, and design trade-offs.
