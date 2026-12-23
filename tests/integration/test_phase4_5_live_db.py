"""Live PostgreSQL integration tests for Phase 4 (Quiz) and Phase 5 (Router)."""

from contextlib import contextmanager
import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.api.main import create_app
from app.config import Settings
from app.db import create_pool, run_migrations
from app.indexing.pipeline import index_repository
from app.ingestion.cloner import ClonedRepo
from app.llm.base import LLMResponse
from app.security import validate_github_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class _Dim384Embedder:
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
def test_live_phase4_quiz_and_phase5_router():
    settings = Settings(EMBEDDING_DIM=384, MIN_SIMILARITY_SCORE=0.0)
    run_migrations(settings.database_url)
    pool = create_pool(settings.database_url)
    embedder = _Dim384Embedder()
    sample_repo = PROJECT_ROOT / "eval_data" / "sample_repo"

    @contextmanager
    def fake_cloner(raw_url: str, _cfg: Settings):
        yield ClonedRepo(
            path=sample_repo,
            commit_sha="f" * 40,
            parsed_url=validate_github_url(raw_url),
        )

    repo_id = None
    try:
        summary = index_repository(
            raw_url="https://github.com/repoviva-test/quiz-router-sample",
            settings=settings,
            pool=pool,
            embedder=embedder,
            cloner=fake_cloner,
        )
        repo_id = summary.repo_id

        # Pick one real chunk_id for billing.py so the fake quiz cites a real DB row.
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id FROM code_chunks WHERE repo_id = %s AND file_path = 'billing.py' AND content LIKE %s LIMIT 1;",
                    (repo_id, "%MAX_DISCOUNT_PERCENT%"),
                )
                billing_chunk_id = int(cur.fetchone()[0])

        class _QuizLLM:
            def __init__(self):
                self.calls = 0

            def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
                self.calls += 1
                if self.calls > 1:
                    # Blind support check call for the accepted billing.py question.
                    return LLMResponse(
                        text='{"supported_options": ["C"], "reason": "MAX_DISCOUNT_PERCENT is 50.0."}',
                        model="fake-groq",
                    )
                payload = {
                    "questions": [
                        {
                            "question_text": "What is MAX_DISCOUNT_PERCENT in billing.py?",
                            "options": {"A": "10.0", "B": "25.0", "C": "50.0", "D": "75.0"},
                            "correct_option": "C",
                            "explanation": "billing.py defines MAX_DISCOUNT_PERCENT = 50.0.",
                            "cited_chunk_id": billing_chunk_id,
                            "evidence_quote": "MAX_DISCOUNT_PERCENT = 50.0",
                        },
                        {
                            "question_text": "Fake unsupported question",
                            "options": {"A": "x", "B": "y", "C": "z", "D": "w"},
                            "correct_option": "A",
                            "explanation": "Hallucinated",
                            "cited_chunk_id": billing_chunk_id,
                            "evidence_quote": "nonexistent snippet here",
                        },
                    ]
                }
                return LLMResponse(
                    text=json.dumps(payload),
                    model="fake-groq",
                    prompt_tokens=110,
                    completion_tokens=70,
                )

        app = create_app(
            settings=settings,
            pool=pool,
            embedder=embedder,
            llm_client=_QuizLLM(),
            run_db_migrations=False,
        )
        with TestClient(app) as client:
            created = client.post(
                f"/repos/{repo_id}/quizzes",
                json={"topic": "MAX_DISCOUNT_PERCENT billing", "count": 2, "retrieval_mode": "keyword"},
            )
            assert created.status_code == 200
            quiz = created.json()
            assert quiz["accepted_count"] == 1
            assert quiz["rejected_count"] == 1
            assert quiz["questions"][0]["validation_status"] == "accepted"
            assert quiz["questions"][0]["citation"]["commit_sha"] == "f" * 40
            assert quiz["questions"][1]["validation_status"] == "rejected"

            listed = client.get(f"/repos/{repo_id}/quizzes")
            assert listed.status_code == 200
            assert len(listed.json()) == 1

            routed = client.post(
                f"/repos/{repo_id}/route",
                json={"message": "Run semgrep to find leaked secrets"},
            )
            assert routed.status_code == 200
            assert routed.json()["intent"] == "scan"
            assert routed.json()["method"] == "rule"
    finally:
        if repo_id is not None:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM repositories WHERE id = %s;", (repo_id,))
                conn.commit()
        pool.close()
