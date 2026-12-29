"""Integration tests for FastAPI Phase 1 endpoints (plus optional live PostgreSQL test)."""

from contextlib import contextmanager
from datetime import datetime, timezone
import os
from uuid import UUID

from fastapi.testclient import TestClient
import pytest

from app.api.main import create_app
from app.config import Settings
from app.ingestion.cloner import ClonedRepo
from app.llm.base import LLMResponse
from app.security import validate_github_url


class _FakeEmbedder:
    model_name = "fake-mini"
    dim = 3

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.8, 0.2, 0.0] for _ in texts]

    def embed_query(self, _text: str) -> list[float]:
        return [0.8, 0.2, 0.0]


class _FakeLLM:
    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
        # Cite chunk id 101 if present in context.
        if 'id="101"' in user_prompt:
            return LLMResponse(
                text='{"abstained": false, "answer": "add returns a + b.", "cited_chunk_ids": [101]}',
                model="fake-groq",
                prompt_tokens=80,
                completion_tokens=15,
            )
        return LLMResponse(
            text='{"abstained": true, "answer": "I don\'t know.", "cited_chunk_ids": []}',
            model="fake-groq",
            prompt_tokens=40,
            completion_tokens=10,
        )


class _FakeCursor:
    def __init__(self, store: dict):
        self.store = store
        self._last = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, sql: str, params=None):
        s = " ".join(sql.split()).lower()
        if s == "select 1;":
            self._last = [(1,)]
        elif s.startswith("select commit_sha, status, file_tree from repositories where id ="):
            repo = self.store["repos"].get(params[0])
            self._last = [(repo["commit_sha"], repo["status"], repo.get("file_tree", ""))] if repo else []
        elif s.startswith("select id, url, owner, name, commit_sha, status"):
            repo = self.store["repos"].get(params[0])
            self._last = [self._repo_tuple(repo)] if repo else []
        elif s.startswith("select r.id, r.url, r.owner, r.name, r.commit_sha, r.status"):
            self._last = [self._repo_tuple(r) + (0,) for r in self.store["repos"].values()]
        elif s.startswith("select id, file_path, stage, error_type, message, created_at"):
            self._last = []
        elif "and language in ('markdown', 'config')" in s:
            self._last = []
        elif "from code_chunks" in s:
            self._last = [
                (
                    101,
                    "b" * 40,
                    "math_utils.py",
                    "python",
                    "add",
                    "function",
                    1,
                    2,
                    "def add(a, b):\n    return a + b",
                    0.91,
                )
            ]
        elif s.startswith("insert into query_logs"):
            self.store["query_logs"].append(params)
            self._last = []
        else:
            self._last = []

    @staticmethod
    def _repo_tuple(r: dict):
        return (
            r["id"],
            r["url"],
            r["owner"],
            r["name"],
            r["commit_sha"],
            r["status"],
            r["file_count"],
            r["chunk_count"],
            r["total_bytes"],
            r["indexing_duration_ms"],
            r["error_message"],
            r["created_at"],
        )

    def fetchone(self):
        return self._last[0] if self._last else None

    def fetchall(self):
        return list(self._last or [])


class _FakeConn:
    def __init__(self, store: dict):
        self.store = store

    def cursor(self):
        return _FakeCursor(self.store)

    def commit(self):
        pass


class _FakePool:
    def __init__(self, store: dict):
        self.store = store

    @contextmanager
    def connection(self):
        yield _FakeConn(self.store)

    def close(self):
        pass


def _make_client(llm_client=None):
    repo_id = UUID("11111111-1111-1111-1111-111111111111")
    store = {
        "repos": {
            repo_id: {
                "id": repo_id,
                "url": "https://github.com/acme/demo",
                "owner": "acme",
                "name": "demo",
                "commit_sha": "b" * 40,
                "status": "ready",
                "file_count": 1,
                "chunk_count": 1,
                "total_bytes": 42,
                "indexing_duration_ms": 120,
                "error_message": None,
                "created_at": datetime.now(timezone.utc),
            }
        },
        "query_logs": [],
    }
    settings = Settings(EMBEDDING_DIM=3, MIN_SIMILARITY_SCORE=0.2)
    app = create_app(
        settings=settings,
        pool=_FakePool(store),
        embedder=_FakeEmbedder(),
        llm_client=llm_client or _FakeLLM(),
        run_db_migrations=False,
    )
    return TestClient(app), repo_id, store


def test_health_and_repo_endpoints():
    client, repo_id, _store = _make_client()
    with client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["database"] == "ok"

        listed = client.get("/repos")
        assert listed.status_code == 200
        assert listed.json()[0]["owner"] == "acme"

        detail = client.get(f"/repos/{repo_id}")
        assert detail.status_code == 200
        assert detail.json()["commit_sha"] == "b" * 40

        missing = client.get("/repos/22222222-2222-2222-2222-222222222222")
        assert missing.status_code == 404


def test_removed_graph_and_eval_endpoints_return_404():
    client, repo_id, _store = _make_client()
    with client:
        assert client.get(f"/repos/{repo_id}/graph").status_code == 404
        assert client.get(f"/repos/{repo_id}/eval").status_code == 404
        assert client.post(f"/repos/{repo_id}/eval", json={}).status_code == 404


def test_post_repo_rejects_invalid_url():
    client, _repo_id, _store = _make_client()
    with client:
        resp = client.post("/repos", json={"url": "http://127.0.0.1/secret/repo"})
        assert resp.status_code == 400


def test_ask_returns_citations_and_masks_question_in_log():
    client, repo_id, store = _make_client()
    leaked_secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    with client:
        resp = client.post(
            f"/repos/{repo_id}/ask",
            json={"question": f"What does add do? (my token {leaked_secret})"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["abstained"] is False
        assert data["answer"] == "add returns a + b."
        assert len(data["citations"]) == 1
        assert data["citations"][0]["file_path"] == "math_utils.py"
        assert data["citations"][0]["commit_sha"] == "b" * 40
        assert data["total_tokens"] == 95
        assert leaked_secret not in data["question"]

        # Verify query_logs received masked question and commit-pinned citation metadata.
        assert len(store["query_logs"]) == 1
        logged_question = store["query_logs"][0][2]
        assert leaked_secret not in logged_question
        assert "[REDACTED]" in logged_question


def test_ask_returns_502_and_logs_when_llm_returns_invalid_json(caplog):
    class _BrokenLLM:
        def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
            return LLMResponse(text="not json at all", model="fake-groq")

    client, repo_id, store = _make_client(llm_client=_BrokenLLM())

    with client, caplog.at_level("WARNING"):
        resp = client.post(
            f"/repos/{repo_id}/ask",
            json={"question": "What does add do?"},
        )
    assert resp.status_code == 502
    assert "invalid JSON" in resp.json()["detail"]
    assert len(store["query_logs"]) == 0
    assert any("invalid JSON" in rec.message or "malformed" in rec.message.lower() for rec in caplog.records)


@pytest.mark.skipif(
    os.getenv("RUN_DB_TESTS") != "1",
    reason="Set RUN_DB_TESTS=1 with PostgreSQL+pgvector running to execute live DB test.",
)
def test_live_postgres_indexing_and_vector_search(tmp_path):
    """End-to-end DB integration test using real PostgreSQL+pgvector and a fake cloner."""
    from app.db import create_pool, run_migrations
    from app.indexing.pipeline import index_repository
    from app.retrieval.vector import search_similar_chunks

    settings = Settings(EMBEDDING_DIM=384, MIN_SIMILARITY_SCORE=0.1)
    run_migrations(settings.database_url)
    pool = create_pool(settings.database_url)

    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    secret = "gsk_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    (repo_dir / "service.py").write_text(
        f'API_KEY = "{secret}"\n\ndef compute_tax(amount: float) -> float:\n    return amount * 0.18\n',
        encoding="utf-8",
    )

    class _Dim384FakeEmbedder:
        model_name = "fake-384"
        dim = 384

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0] + [0.0] * 383 for _ in texts]

        def embed_query(self, _text: str) -> list[float]:
            return [1.0] + [0.0] * 383

    @contextmanager
    def fake_cloner(raw_url: str, _cfg: Settings):
        yield ClonedRepo(
            path=repo_dir,
            commit_sha="c" * 40,
            parsed_url=validate_github_url(raw_url),
        )

    try:
        summary = index_repository(
            raw_url="https://github.com/repoviva-test/sample",
            settings=settings,
            pool=pool,
            embedder=_Dim384FakeEmbedder(),
            cloner=fake_cloner,
        )
        assert summary.status == "ready"
        assert summary.chunk_count >= 1

        with pool.connection() as conn:
            hits = search_similar_chunks(
                conn=conn,
                repo_id=summary.repo_id,
                query_embedding=[1.0] + [0.0] * 383,
                top_k=5,
                min_similarity=0.1,
            )
            assert len(hits) >= 1
            assert all(secret not in h.content for h in hits)
            # Clean up test row.
            with conn.cursor() as cur:
                cur.execute("DELETE FROM repositories WHERE id = %s;", (summary.repo_id,))
            conn.commit()
    finally:
        pool.close()
