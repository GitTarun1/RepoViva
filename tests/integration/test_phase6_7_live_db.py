"""Live PostgreSQL integration test for Phase 6 code graph storage, expansion, and /graph API."""

from contextlib import contextmanager
import os
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest

from app.api.main import create_app
from app.config import Settings
from app.db import create_pool, run_migrations
from app.evaluation.dataset import load_eval_dataset
from app.evaluation.runner import run_evaluation
from app.indexing.pipeline import index_repository
from app.ingestion.cloner import ClonedRepo
from app.retrieval.service import retrieve_chunks
from app.security import validate_github_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class _Dim384HashEmbedder:
    model_name = "test-hash-384"
    dim = 384

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * 384
        for tok in text.lower().replace("_", " ").split():
            vec[hash(tok) % 384] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec] if norm > 0 else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


@pytest.mark.skipif(
    os.getenv("RUN_DB_TESTS") != "1",
    reason="Set RUN_DB_TESTS=1 with PostgreSQL+pgvector running to execute live DB tests.",
)
def test_live_phase6_code_graph_edges_retrieval_and_eval(tmp_path):
    settings = Settings(EMBEDDING_DIM=384, MIN_SIMILARITY_SCORE=0.05, RATE_LIMIT_ENABLED=False)
    run_migrations(settings.database_url)
    pool = create_pool(settings.database_url)
    embedder = _Dim384HashEmbedder()

    sample_dir = tmp_path / "sample_repo"
    shutil.copytree(PROJECT_ROOT / "eval_data" / "sample_repo", sample_dir)
    dataset = load_eval_dataset(PROJECT_ROOT / "eval_data" / "sample_40_questions.json")

    @contextmanager
    def fake_cloner(raw_url: str, _cfg: Settings, target_commit_sha: str | None = None):
        yield ClonedRepo(
            path=sample_dir,
            commit_sha=target_commit_sha or ("6" * 40),
            parsed_url=validate_github_url(raw_url),
        )

    repo_id = None
    try:
        idx = index_repository(
            raw_url="https://github.com/repoviva-test/phase6-graph",
            settings=settings,
            pool=pool,
            embedder=embedder,
            cloner=fake_cloner,
        )
        repo_id = idx.repo_id
        assert idx.edge_count > 0

        with pool.connection() as conn:
            hits = retrieve_chunks(
                conn=conn,
                repo_id=repo_id,
                question="calculate_invoice_total",
                embedder=embedder,
                settings=settings,
                mode="hybrid_graph",
                top_k=5,
            )
            assert len(hits) == 5
            assert any(h.file_path == "billing.py" for h in hits)

        eval_run = run_evaluation(
            repo_id=repo_id,
            dataset=dataset,
            mode="hybrid_graph",
            pool=pool,
            embedder=embedder,
            settings=settings,
            run_generation=False,
        )
        assert eval_run.status == "completed"
        assert eval_run.completed_count == 40
        assert eval_run.recall_at_5 is not None

        app = create_app(settings=settings, pool=pool, embedder=embedder, run_db_migrations=False)
        with TestClient(app) as client:
            resp = client.get(f"/repos/{repo_id}/graph")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total_edges"] > 0
            assert data["resolved_edges"] > 0
            assert any(
                e["target_symbol"] == "apply_discount" and e["target_chunk_id"] is not None
                for e in data["edges"]
            )

            filtered = client.get(f"/repos/{repo_id}/graph?symbol=apply_discount")
            assert filtered.status_code == 200
            assert all(e["target_symbol"].lower() == "apply_discount" for e in filtered.json()["edges"])
    finally:
        if repo_id is not None:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM repositories WHERE id = %s;", (repo_id,))
                conn.commit()
        pool.close()
