"""Live PostgreSQL + pgvector + FTS integration tests for Phase 2 and Phase 3."""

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
from app.llm.base import LLMResponse
from app.retrieval.keyword import search_keyword_chunks
from app.retrieval.service import retrieve_chunks
from app.scan.models import RawFinding, ScanExecutionResult
from app.scan.service import scan_repository
from app.security import validate_github_url

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class _Dim384KeywordHashEmbedder:
    """Deterministic local test embedder (NOT for real semantic quality claims)."""

    model_name = "test-hash-384"
    dim = 384

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 384
        for token in text.lower().replace("_", " ").split():
            vec[hash(token) % 384] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.mark.skipif(
    os.getenv("RUN_DB_TESTS") != "1",
    reason="Set RUN_DB_TESTS=1 with PostgreSQL+pgvector running to execute live DB tests.",
)
def test_live_phase2_fts_hybrid_eval_and_phase3_scan_separation(tmp_path):
    settings = Settings(EMBEDDING_DIM=384, MIN_SIMILARITY_SCORE=0.05)
    run_migrations(settings.database_url)
    pool = create_pool(settings.database_url)
    embedder = _Dim384KeywordHashEmbedder()

    sample_repo_dir = tmp_path / "sample_repo"
    shutil.copytree(PROJECT_ROOT / "eval_data" / "sample_repo", sample_repo_dir)
    dataset = load_eval_dataset(PROJECT_ROOT / "eval_data" / "sample_40_questions.json")

    @contextmanager
    def fake_cloner(raw_url: str, _cfg: Settings, target_commit_sha: str | None = None):
        yield ClonedRepo(
            path=sample_repo_dir,
            commit_sha=target_commit_sha or ("d" * 40),
            parsed_url=validate_github_url(raw_url),
        )

    repo_id = None
    try:
        summary = index_repository(
            raw_url="https://github.com/repoviva-test/eval-sample",
            settings=settings,
            pool=pool,
            embedder=embedder,
            cloner=fake_cloner,
        )
        repo_id = summary.repo_id
        assert summary.status == "ready"
        assert summary.file_count == 5

        # 1. Verify PostgreSQL FTS keyword search finds exact code identifier.
        with pool.connection() as conn:
            kw_hits = search_keyword_chunks(conn, repo_id, "hmac compare_digest", top_k=5)
            assert len(kw_hits) >= 1
            assert kw_hits[0].file_path == "auth.py"

            hy_hits = retrieve_chunks(
                conn, repo_id, "OrderService MAX_ITEMS_PER_ORDER", embedder, settings, mode="hybrid", top_k=5
            )
            assert len(hy_hits) >= 1
            assert any(h.file_path == "OrderService.java" for h in hy_hits)

        # 2. Verify all 3 modes execute cleanly on the 40-question dataset (retrieval-only).
        for mode in ("vector", "keyword", "hybrid"):
            run = run_evaluation(
                repo_id=repo_id,
                dataset=dataset,
                mode=mode,
                pool=pool,
                embedder=embedder,
                settings=settings,
                run_generation=False,
            )
            assert run.total_questions == 40
            assert run.answerable_count == 32
            assert run.unanswerable_count == 8
            assert run.recall_at_5 is not None
            assert run.mrr is not None
            # Honest NULLs when generation did not run.
            assert run.faithfulness_score is None
            assert run.citation_accuracy is None
            assert run.status == "completed"
            assert run.completed_count == 40

        # 2b. Verify per-question save, rate-limit partial stop (no failed score), and resume.
        from app.evaluation.dataset import EvalDataset, EvalQuestion, ExpectedSource
        from app.llm.base import LLMRateLimitError

        mini_ds = EvalDataset(
            dataset_version="resume-test-v1",
            questions=[
                EvalQuestion(
                    id="r1",
                    question="How does verify_password protect against timing attacks?",
                    expected_sources=[ExpectedSource(file_path="auth.py", start_line=20, end_line=23)],
                ),
                EvalQuestion(
                    id="r2",
                    question="What is DEFAULT_TAX_RATE?",
                    expected_sources=[ExpectedSource(file_path="billing.py", start_line=1, end_line=5)],
                ),
            ],
        )

        class _RateLimitOnSecondLLM:
            def __init__(self, fail_on_q2: bool):
                self.fail_on_q2 = fail_on_q2
                self.calls = 0

            def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
                self.calls += 1
                if "faithfulness" in system_prompt.lower():
                    return LLMResponse(text='{"faithful": true, "reason": "ok"}', model="fake-groq")
                if self.fail_on_q2 and "DEFAULT_TAX_RATE" in user_prompt:
                    raise LLMRateLimitError("daily quota hit", retry_after_seconds=3600)
                # Extract first chunk id present in prompt.
                import re
                m = re.search(r'<untrusted_code_chunk id="(\d+)"', user_prompt)
                cid = int(m.group(1)) if m else 1
                return LLMResponse(
                    text=f'{{"abstained": false, "answer": "Supported.", "cited_chunk_ids": [{cid}]}}',
                    model="fake-groq",
                )

        partial_run = run_evaluation(
            repo_id=repo_id,
            dataset=mini_ds,
            mode="keyword",
            pool=pool,
            embedder=embedder,
            settings=settings,
            llm_client=_RateLimitOnSecondLLM(fail_on_q2=True),
            run_generation=True,
        )
        assert partial_run.status == "partial"
        assert partial_run.completed_count == 1
        assert partial_run.failed_count == 1
        assert partial_run.unfinished_question_ids == ["r2"]

        resume_llm = _RateLimitOnSecondLLM(fail_on_q2=False)
        resumed_run = run_evaluation(
            repo_id=repo_id,
            dataset=mini_ds,
            mode="keyword",
            pool=pool,
            embedder=embedder,
            settings=settings,
            llm_client=resume_llm,
            run_generation=True,
            resume_run_id=partial_run.run_id,
        )
        assert resumed_run.status == "completed"
        assert resumed_run.completed_count == 2
        assert resumed_run.failed_count == 0
        assert resumed_run.unfinished_question_ids == []
        # r1 was already completed so resume only called LLM for r2 (answer + faithfulness = 2 calls).
        assert resume_llm.calls == 2

        # 3. Verify Phase 3 scan storage keeps facts separate from on-demand LLM explanation.
        def fake_semgrep(**_kwargs):
            return ScanExecutionResult(
                scanner="semgrep",
                scanner_version="1.0.0-test",
                config_version="repoviva-semgrep-v1",
                status="completed",
                findings=[
                    RawFinding(
                        scanner="semgrep",
                        rule_id="repoviva-py-eval-exec",
                        severity="ERROR",
                        file_path="auth.py",
                        start_line=1,
                        end_line=1,
                        raw_message="Deterministic scanner fact.",
                        snippet_masked="eval(x)",
                    )
                ],
                duration_ms=42,
            )

        def fake_gitleaks(**_kwargs):
            return ScanExecutionResult(
                scanner="gitleaks",
                scanner_version="8.0.0-test",
                config_version="repoviva-gitleaks-v1",
                status="completed",
                findings=[],
                duration_ms=15,
            )

        scans = scan_repository(
            repo_id=repo_id,
            repo_url="https://github.com/repoviva-test/eval-sample",
            target_commit_sha="d" * 40,
            settings=settings,
            pool=pool,
            cloner=fake_cloner,
            semgrep_runner=fake_semgrep,
            gitleaks_runner=fake_gitleaks,
        )
        assert len(scans) == 2

        class _ExplainLLM:
            def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
                return LLMResponse(
                    text='{"explanation": "AI explanation here.", "recommendation": "Replace eval."}',
                    model="fake-groq",
                )

        app = create_app(
            settings=settings,
            pool=pool,
            embedder=embedder,
            llm_client=_ExplainLLM(),
            run_db_migrations=False,
        )
        with TestClient(app) as client:
            assert client.get(f"/repos/{repo_id}/eval").status_code == 404
            assert client.get(f"/repos/{repo_id}/graph").status_code == 404

            scans_resp = client.get(f"/repos/{repo_id}/scans")
            assert scans_resp.status_code == 200
            findings = scans_resp.json()["findings"]
            assert len(findings) == 1
            assert findings[0]["facts"]["raw_message"] == "Deterministic scanner fact."
            assert findings[0]["llm_analysis"] is None

            finding_id = findings[0]["id"]
            explain_resp = client.post(f"/findings/{finding_id}/explain")
            assert explain_resp.status_code == 200
            explained = explain_resp.json()
            # Scanner facts remain unchanged while llm_analysis is populated separately.
            assert explained["facts"]["raw_message"] == "Deterministic scanner fact."
            assert explained["llm_analysis"]["explanation"] == "AI explanation here."
            assert explained["llm_analysis"]["recommendation"] == "Replace eval."

            # Re-run scan with a new semgrep finding and a gitleaks finding:
            # GET /scans must return only the latest scan's findings per scanner.
            def fake_semgrep_v2(**_kwargs):
                return ScanExecutionResult(
                    scanner="semgrep",
                    scanner_version="1.0.0-test",
                    config_version="repoviva-semgrep-v1",
                    status="completed",
                    findings=[
                        RawFinding(
                            scanner="semgrep",
                            rule_id="repoviva-py-exec",
                            severity="ERROR",
                            file_path="billing.py",
                            start_line=2,
                            end_line=2,
                            raw_message="Latest semgrep finding.",
                            snippet_masked="exec(y)",
                        )
                    ],
                    duration_ms=40,
                )

            def fake_gitleaks_v2(**_kwargs):
                return ScanExecutionResult(
                    scanner="gitleaks",
                    scanner_version="8.0.0-test",
                    config_version="repoviva-gitleaks-v1",
                    status="completed",
                    findings=[
                        RawFinding(
                            scanner="gitleaks",
                            rule_id="generic-api-key",
                            severity="HIGH",
                            file_path="auth.py",
                            start_line=3,
                            end_line=3,
                            raw_message="Latest gitleaks finding.",
                            snippet_masked="[REDACTED]",
                        )
                    ],
                    duration_ms=12,
                )

            scan_repository(
                repo_id=repo_id,
                repo_url="https://github.com/repoviva-test/eval-sample",
                target_commit_sha="d" * 40,
                settings=settings,
                pool=pool,
                cloner=fake_cloner,
                semgrep_runner=fake_semgrep_v2,
                gitleaks_runner=fake_gitleaks_v2,
            )
            latest_findings = client.get(f"/repos/{repo_id}/scans").json()["findings"]
            messages = {f["facts"]["raw_message"] for f in latest_findings}
            assert messages == {"Latest semgrep finding.", "Latest gitleaks finding."}
    finally:
        if repo_id is not None:
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM repositories WHERE id = %s;", (repo_id,))
                conn.commit()
        pool.close()


@pytest.mark.skipif(
    os.getenv("RUN_DB_TESTS") != "1",
    reason="Set RUN_DB_TESTS=1 with PostgreSQL+pgvector running to execute live DB tests.",
)
def test_live_migration007_rebuild_and_older_commit_cleanup(tmp_path):
    settings = Settings(EMBEDDING_DIM=384, MIN_SIMILARITY_SCORE=0.05)
    run_migrations(settings.database_url)
    pool = create_pool(settings.database_url)
    embedder = _Dim384KeywordHashEmbedder()

    repo_dir = tmp_path / "overview_repo"
    repo_dir.mkdir()
    (repo_dir / "README.md").write_text("# Demo App\nRuns with FastAPI.\n", encoding="utf-8")
    (repo_dir / "requirements.txt").write_text("fastapi==0.168.4\n", encoding="utf-8")
    (repo_dir / ".env").write_text("GROQ_API_KEY=gsk_supersecretvalue123456\n", encoding="utf-8")
    (repo_dir / "main.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    created_ids = []
    try:
        # Verify migration 007 removed code_edges and router columns, and added file_tree.
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT EXISTS (
                        SELECT 1 FROM information_schema.tables
                        WHERE table_schema = 'public' AND table_name = 'code_edges'
                    );
                    """
                )
                assert cur.fetchone()[0] is False
                cur.execute(
                    """
                    SELECT column_name FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = 'query_logs';
                    """
                )
                qlog_cols = {r[0] for r in cur.fetchall()}
                assert not ({"router_method", "predicted_intent", "router_confidence"} & qlog_cols)

        def _make_cloner(sha: str):
            @contextmanager
            def _cloner(raw_url: str, _cfg: Settings):
                yield ClonedRepo(
                    path=repo_dir,
                    commit_sha=sha,
                    parsed_url=validate_github_url(raw_url),
                )
            return _cloner

        url = "https://github.com/repoviva-test/overview-cleanup"
        v1 = index_repository(url, settings, pool, embedder, cloner=_make_cloner("1" * 40))
        created_ids.append(v1.repo_id)
        assert v1.already_indexed is False
        assert v1.file_count == 3  # README.md, requirements.txt, main.py (NOT .env)

        # Re-indexing same commit rebuilds instead of skipping.
        v1_rebuilt = index_repository(url, settings, pool, embedder, cloner=_make_cloner("1" * 40))
        assert v1_rebuilt.repo_id == v1.repo_id
        assert v1_rebuilt.already_indexed is False

        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT file_tree FROM repositories WHERE id = %s;", (v1.repo_id,))
                tree = cur.fetchone()[0]
                assert "README.md" in tree
                assert ".env" not in tree
                cur.execute("SELECT DISTINCT file_path FROM code_chunks WHERE repo_id = %s;", (v1.repo_id,))
                paths = {r[0] for r in cur.fetchall()}
                assert paths == {"README.md", "requirements.txt", "main.py"}

                # Seed a query_log, scan, and quiz on v1 so we can prove CASCADE cleanup.
                cur.execute(
                    """
                    INSERT INTO query_logs (repo_id, commit_sha, question, answer, abstained, retrieval_mode, retrieval_latency_ms)
                    VALUES (%s, %s, 'q?', 'a.', false, 'hybrid', 10);
                    """,
                    (v1.repo_id, "1" * 40),
                )
                cur.execute(
                    """
                    INSERT INTO security_scans (id, repo_id, commit_sha, scanner, config_version, status)
                    VALUES ('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', %s, %s, 'semgrep', 'v1', 'completed');
                    """,
                    (v1.repo_id, "1" * 40),
                )
                cur.execute(
                    """
                    INSERT INTO quizzes (id, repo_id, commit_sha, topic, requested_count)
                    VALUES ('bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb', %s, %s, 'greet', 1);
                    """,
                    (v1.repo_id, "1" * 40),
                )
            conn.commit()

        # Indexing a newer commit deletes v1 and cascades its logs, scans, and quizzes.
        v2 = index_repository(url, settings, pool, embedder, cloner=_make_cloner("2" * 40))
        created_ids.append(v2.repo_id)
        assert v2.repo_id != v1.repo_id

        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM repositories WHERE url = %s;", (url,))
                assert [r[0] for r in cur.fetchall()] == [v2.repo_id]
                for table in ("query_logs", "security_scans", "quizzes"):
                    cur.execute(f"SELECT COUNT(*) FROM {table} WHERE repo_id = %s;", (v1.repo_id,))
                    assert cur.fetchone()[0] == 0
    finally:
        with pool.connection() as conn:
            with conn.cursor() as cur:
                for rid in created_ids:
                    cur.execute("DELETE FROM repositories WHERE id = %s;", (rid,))
            conn.commit()
        pool.close()
