# RepoViva

**Live demo:** https://repoviva.streamlit.app/

Paste a public GitHub link (`https://github.com/owner/repo`) — or click **Try an example repo** — and do three things:

1. **Ask** — Ask questions about the code and get answers with source file and line numbers. If the code does not answer the question, RepoViva says it doesn't know.
2. **Security Scan** — Check the code with **Semgrep** (code bugs) and **Gitleaks** (leaked secrets) using RepoViva's own rules, and click **Explain** on any finding for a plain-language explanation and fix suggestion.
3. **Quiz** — Generate 1 to 5 multiple-choice questions on any topic in the repo. Every answer is checked against the actual code before it is shown.

Python and Java repositories are supported, along with project docs and config files (`README*`, `requirements*.txt`, `pyproject.toml`, `package.json`, `pom.xml`, `build.gradle`, `Dockerfile`, and `docker-compose.yml`) so Ask can answer general questions about purpose, tech stack, setup, and structure. `.env` files are never indexed.

> **Hosted demo note:** Security scanning is off on Streamlit Community Cloud because of free hosting limits. To use Security Scan, clone the repo and run it with Docker:
>
> ```bash
> git clone https://github.com/GitTarun1/RepoViva.git
> cd RepoViva
> cp .env.example .env    # Windows: Copy-Item .env.example .env
> # add GROQ_API_KEY to .env
> docker compose up --build
> # open http://127.0.0.1:8501
> ```

---

## How It Works

```mermaid
flowchart LR
    UI["Streamlit UI"] --> API["FastAPI Backend"]
    API --> CLONE["Safe Shallow Clone (never runs repo code)"]
    CLONE --> INDEX["tree-sitter Chunks + Secret Masking + Local Embeddings"]
    INDEX --> DB[("PostgreSQL (pgvector + Full-Text Search)")]
    API --> SEARCH["Hybrid Search (Vector + Keyword)"]
    SEARCH --> DB
    API --> LLM["Groq LLM"]
    API --> SCAN["Semgrep & Gitleaks (RepoViva rules only)"]
```

- **No code execution:** RepoViva only reads supported source, doc, and config files (never `.env` files). It never runs repo code or installs repo dependencies.
- **Secret protection:** Likely secrets (including tokens, private keys, quoted literals, unquoted YAML/`.properties` values, Dockerfile `ENV`, XML tags, Gradle literals, and database connection URLs) are replaced with `[REDACTED]` before storing, logging, or sending text to the LLM.
- **Session-only UI:** Each browser session shows only the repository indexed in that session — there is no shared dropdown of previously indexed repos across devices.
- **Token budget safety:** Ask prompts trim overview docs first, then code chunks, so prompt plus reply stays under 8,000 tokens. If the free AI limit is reached, the UI shows a plain message to try again later.
- **Repo isolation:** Scanner rules and ignore files inside the target repo are ignored. Scans run on the exact commit that was indexed.
- **Grounded answers & quizzes:** Citations are checked against the retrieved code, overview docs, and file tree on the server. Quiz answers stay hidden until you pick an option, and questions pass both schema/quote checks and a blind second LLM check before appearing in the UI.
- **Offline evaluation CLI:** The evaluation runner stays available via `python -m app.evaluation.cli` for measuring retrieval accuracy (there are no `/eval` or `/graph` HTTP endpoints).
- **Latest versions only:** Re-indexing the same commit rebuilds it; indexing a newer commit deletes older versions of that repo (along with their scans, quizzes, and logs). Security Scan shows only the latest scan's findings for each scanner.

---

## Run Locally

### Option 1 — Docker Compose (includes Semgrep and Gitleaks)

```powershell
Copy-Item .env.example .env
# Add your GROQ_API_KEY in .env
docker compose up --build
```

- App: `http://127.0.0.1:8501`
- API docs: `http://127.0.0.1:8000/docs`

### Option 2 — Local Python (Database in Docker)

```powershell
Copy-Item .env.example .env
# Add your GROQ_API_KEY in .env

docker compose up -d db
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# Terminal 1 — Backend
.\.venv\Scripts\uvicorn.exe app.api.main:app --reload

# Terminal 2 — UI
.\.venv\Scripts\streamlit.exe run app/ui/app.py
```

If Semgrep or Gitleaks is not installed on your computer, the **Security Scan** tab will tell you which one to install.

---

## Environment Variables

Copy `.env.example` to `.env` and fill in:

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | Your Groq API key from https://console.groq.com/keys |
| `GROQ_MODEL` | Groq model ID (default: `openai/gpt-oss-20b`) |
| `GROQ_REASONING_EFFORT` | Reasoning effort for reasoning models (default: `low`) |
| `DATABASE_URL` | PostgreSQL connection string |
| `APP_PASSWORD` | Optional UI password gate (leave empty to disable) |

---

## Free deployment

**Hosted live:** https://repoviva.streamlit.app/

Host RepoViva for free on **Streamlit Community Cloud** with a **Neon** PostgreSQL database:

1. Create a free database at https://neon.com and copy the **direct** PostgreSQL connection string (`postgresql://...?sslmode=require`, without `-pooler` in the host).
2. Sign in to https://share.streamlit.io with GitHub and click **Create app**.
3. Choose your repository and branch, select **Python 3.13**, and set the main file path to `streamlit_app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   DATABASE_URL = "postgresql://...neon.tech/neondb?sslmode=require"
   GROQ_API_KEY = "gsk_your_key_here"
   # Optional:
   # APP_PASSWORD = "choose-a-strong-password"
   ```
5. Click **Deploy**. On startup, `streamlit_app.py` loads those secrets, starts the FastAPI backend in the background, waits for `/health`, and opens the UI. If startup fails, the cached handle is cleared so you can click **Retry startup**.

Each Streamlit browser session sends its own `X-Session-ID` header over loopback so users don't share one rate-limit bucket.

**Why Security Scan is off on Streamlit Community Cloud:** Streamlit Community Cloud does not build from a `Dockerfile`—it only installs `requirements.txt` (`pip`) and `packages.txt` (`apt`). **Gitleaks** is a Go binary (not on PyPI); Debian Trixie only packages `8.16.0` (which predates the `gitleaks dir` command added in `v8.19.0`), and older Debian releases omit it. **Semgrep** is on PyPI, but running it alongside `sentence-transformers` and PyTorch risks hitting Streamlit Community Cloud's memory limit (690 MB–2.7 GB). When both scanners are missing, the UI disables **Run security scan** and shows Docker setup steps. Use a container host running the included `Dockerfile` (or local Docker Compose) when you need Security Scan.

---

## Run Tests

Install dev dependencies first (`requirements-dev.txt` includes `requirements.txt` and `pytest`):

```powershell
.\.venv\Scripts\pip.exe install -r requirements-dev.txt

# Unit and mocked API tests
.\.venv\Scripts\python.exe -m pytest -v

# Full suite including live PostgreSQL tests (with db running)
$env:RUN_DB_TESTS="1"; .\.venv\Scripts\python.exe -m pytest -v
```

See [DECISIONS.md](DECISIONS.md) for library versions and design notes.
