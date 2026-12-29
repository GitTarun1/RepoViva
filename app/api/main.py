"""FastAPI entrypoint exposing RepoViva Ask, Security Scan, and Quiz endpoints."""

from contextlib import asynccontextmanager
import json
import logging
import time
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from psycopg_pool import ConnectionPool

from app.api.rate_limit import (
    SlidingWindowRateLimiter,
    rate_limit_exceeded_response,
    rate_limit_key_from_request,
)
from app.api.schemas import (
    AskRequest,
    AskResponse,
    CitationResponse,
    CreateQuizRequest,
    CreateRepoRequest,
    FindingFacts,
    FindingLLMAnalysis,
    HealthResponse,
    IndexingErrorResponse,
    QuizCitationResponse,
    QuizQuestionResponse,
    QuizResponse,
    RepoDetailResponse,
    RepoScansResponse,
    RepoSummaryResponse,
    SecurityFindingResponse,
    SecurityScanResponse,
)
from app.config import Settings, get_settings
from app.db import create_pool, run_migrations
from app.indexing.embedder import Embedder, LocalSentenceTransformerEmbedder
from app.indexing.pipeline import IndexingTimeoutError, index_repository
from app.ingestion.cloner import CloneError
from app.ingestion.filters import RepoLimitError, overview_file_priority
from app.llm.base import LLMClient, LLMConfigError, LLMError, LLMRateLimitError
from app.llm.groq import GroqClient
from app.llm.qa import answer_question
from app.quiz.generator import generate_quiz, save_quiz
from app.retrieval.service import retrieve_chunks
from app.retrieval.vector import RetrievedChunk
from app.scan.explainer import explain_finding
from app.scan.service import scan_repository
from app.security import SecurityValidationError, mask_secrets

logger = logging.getLogger(__name__)


def _fetch_overview_chunks(conn, repo_id: UUID) -> list[RetrievedChunk]:
    """Load README and dependency chunks ordered by prompt priority."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                id, commit_sha, file_path, language,
                symbol_name, symbol_kind, start_line, end_line, content
            FROM code_chunks
            WHERE repo_id = %s
              AND language IN ('markdown', 'config')
            ORDER BY file_path ASC, start_line ASC;
            """,
            (repo_id,),
        )
        rows = cur.fetchall()

    prioritized: list[tuple[int, str, int, RetrievedChunk]] = []
    for row in rows:
        priority = overview_file_priority(row[2])
        if priority is None:
            continue
        prioritized.append(
            (
                priority,
                row[2],
                int(row[6]),
                RetrievedChunk(
                    chunk_id=int(row[0]),
                    commit_sha=row[1],
                    file_path=row[2],
                    language=row[3],
                    symbol_name=row[4],
                    symbol_kind=row[5],
                    start_line=int(row[6]),
                    end_line=int(row[7]),
                    content=row[8],
                    similarity=0.0,
                ),
            )
        )
    prioritized.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in prioritized]


def create_app(
    settings: Settings | None = None,
    pool: ConnectionPool | None = None,
    embedder: Embedder | None = None,
    llm_client: LLMClient | None = None,
    run_db_migrations: bool = True,
) -> FastAPI:
    """Create the FastAPI app with optional injected dependencies for testing."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_pool = pool is None
        if run_db_migrations and pool is None:
            run_migrations(cfg.database_url)

        app.state.settings = cfg
        app.state.pool = pool if pool is not None else create_pool(cfg.database_url)
        app.state.embedder = (
            embedder
            if embedder is not None
            else LocalSentenceTransformerEmbedder(cfg.embedding_model, cfg.embedding_dim)
        )
        app.state.llm_client = llm_client if llm_client is not None else GroqClient(cfg)
        try:
            yield
        finally:
            if owns_pool and app.state.pool is not None:
                app.state.pool.close()

    app = FastAPI(
        title="RepoViva API",
        description="Ask questions about a public GitHub repository, scan it for security issues, and take quizzes.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        if cfg.rate_limit_enabled and request.url.path != "/health":
            limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
            allowed, retry_after = limiter.check(rate_limit_key_from_request(request))
            if not allowed:
                return rate_limit_exceeded_response(retry_after)
        return await call_next(request)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        db_status = "ok"
        try:
            with request.app.state.pool.connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
                    cur.fetchone()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc

        s: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            database=db_status,
            groq_model=s.groq_model,
            embedding_model=s.embedding_model,
        )

    @app.post("/repos", response_model=RepoSummaryResponse)
    def create_repo(body: CreateRepoRequest, request: Request) -> RepoSummaryResponse:
        s: Settings = request.app.state.settings
        try:
            summary = index_repository(
                raw_url=body.url,
                settings=s,
                pool=request.app.state.pool,
                embedder=request.app.state.embedder,
            )
        except SecurityValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RepoLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except IndexingTimeoutError as exc:
            raise HTTPException(status_code=504, detail=str(exc)) from exc
        except CloneError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return RepoSummaryResponse(
            id=summary.repo_id,
            url=summary.url,
            owner=summary.owner,
            name=summary.name,
            commit_sha=summary.commit_sha,
            status=summary.status,
            file_count=summary.file_count,
            chunk_count=summary.chunk_count,
            total_bytes=summary.total_bytes,
            indexing_duration_ms=summary.indexing_duration_ms,
            error_count=summary.error_count,
        )

    @app.get("/repos", response_model=list[RepoSummaryResponse])
    def list_repos(request: Request) -> list[RepoSummaryResponse]:
        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        r.id, r.url, r.owner, r.name, r.commit_sha, r.status,
                        r.file_count, r.chunk_count, r.total_bytes,
                        r.indexing_duration_ms, r.error_message, r.created_at,
                        (SELECT COUNT(*) FROM indexing_errors e WHERE e.repo_id = r.id) AS error_count
                    FROM repositories r
                    ORDER BY r.created_at DESC;
                    """
                )
                rows = cur.fetchall()

        return [
            RepoSummaryResponse(
                id=row[0],
                url=row[1],
                owner=row[2],
                name=row[3],
                commit_sha=row[4],
                status=row[5],
                file_count=row[6],
                chunk_count=row[7],
                total_bytes=row[8],
                indexing_duration_ms=row[9],
                error_message=row[10],
                created_at=row[11],
                error_count=int(row[12]),
            )
            for row in rows
        ]

    @app.get("/repos/{repo_id}", response_model=RepoDetailResponse)
    def get_repo(repo_id: UUID, request: Request) -> RepoDetailResponse:
        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        id, url, owner, name, commit_sha, status,
                        file_count, chunk_count, total_bytes,
                        indexing_duration_ms, error_message, created_at
                    FROM repositories
                    WHERE id = %s;
                    """,
                    (repo_id,),
                )
                repo = cur.fetchone()
                if repo is None:
                    raise HTTPException(status_code=404, detail="Repository not found.")

                cur.execute(
                    """
                    SELECT id, file_path, stage, error_type, message, created_at
                    FROM indexing_errors
                    WHERE repo_id = %s
                    ORDER BY id ASC;
                    """,
                    (repo_id,),
                )
                error_rows = cur.fetchall()

        errors = [
            IndexingErrorResponse(
                id=int(e[0]),
                file_path=e[1],
                stage=e[2],
                error_type=e[3],
                message=e[4],
                created_at=e[5],
            )
            for e in error_rows
        ]
        return RepoDetailResponse(
            id=repo[0],
            url=repo[1],
            owner=repo[2],
            name=repo[3],
            commit_sha=repo[4],
            status=repo[5],
            file_count=repo[6],
            chunk_count=repo[7],
            total_bytes=repo[8],
            indexing_duration_ms=repo[9],
            error_message=repo[10],
            created_at=repo[11],
            error_count=len(errors),
            errors=errors,
        )

    @app.post("/repos/{repo_id}/ask", response_model=AskResponse)
    def ask_repo(repo_id: UUID, body: AskRequest, request: Request) -> AskResponse:
        s: Settings = request.app.state.settings
        safe_question = mask_secrets(body.question.strip())

        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT commit_sha, status, file_tree FROM repositories WHERE id = %s;",
                    (repo_id,),
                )
                repo_row = cur.fetchone()
                if repo_row is None:
                    raise HTTPException(status_code=404, detail="Repository not found.")
                commit_sha, status, file_tree = repo_row
                if status != "ready":
                    raise HTTPException(
                        status_code=409,
                        detail=f"Repository is not ready for queries (status={status}).",
                    )

            overview_chunks = _fetch_overview_chunks(conn, repo_id)
            retrieval_start = time.monotonic()
            chunks = retrieve_chunks(
                conn=conn,
                repo_id=repo_id,
                question=safe_question,
                embedder=request.app.state.embedder,
                settings=s,
                mode=body.retrieval_mode,
                top_k=s.top_k_chunks,
            )
            retrieval_latency_ms = int((time.monotonic() - retrieval_start) * 1000)

        try:
            result = answer_question(
                question=safe_question,
                chunks=chunks,
                llm=request.app.state.llm_client,
                overview_chunks=overview_chunks,
                file_tree=file_tree or "",
                commit_sha=commit_sha,
            )
        except LLMConfigError as exc:
            logger.warning("LLM config error for repo %s: %s", repo_id, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMRateLimitError as exc:
            logger.warning("LLM rate limit hit for repo %s: %s", repo_id, exc)
            raise HTTPException(
                status_code=429,
                detail="Free limit reached. Please try again later.",
            ) from exc
        except LLMError as exc:
            logger.warning("LLM error for repo %s: %s", repo_id, exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        citation_records = [
            {
                "chunk_id": c.chunk_id,
                "file_path": c.file_path,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "commit_sha": c.commit_sha,
            }
            for c in result.citations
        ]

        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO query_logs (
                        repo_id, commit_sha, question, answer, abstained,
                        citations, retrieval_mode, retrieval_latency_ms,
                        llm_latency_ms, prompt_tokens, completion_tokens,
                        total_tokens, model_name
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        repo_id,
                        commit_sha,
                        safe_question,
                        result.answer,
                        result.abstained,
                        json.dumps(citation_records),
                        body.retrieval_mode,
                        retrieval_latency_ms,
                        result.llm_latency_ms,
                        result.prompt_tokens,
                        result.completion_tokens,
                        result.total_tokens,
                        result.model,
                    ),
                )
            conn.commit()

        return AskResponse(
            repo_id=repo_id,
            commit_sha=commit_sha,
            question=safe_question,
            answer=result.answer,
            abstained=result.abstained,
            citations=[CitationResponse(**c.model_dump()) for c in result.citations],
            retrieval_mode=body.retrieval_mode,
            retrieval_latency_ms=retrieval_latency_ms,
            llm_latency_ms=result.llm_latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            model=result.model,
        )

    # --- Security Scan endpoints ---

    @app.post("/repos/{repo_id}/scan", response_model=list[SecurityScanResponse])
    def run_repo_scan(repo_id: UUID, request: Request) -> list[SecurityScanResponse]:
        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT url, commit_sha FROM repositories WHERE id = %s;", (repo_id,))
                row = cur.fetchone()
                if row is None:
                    raise HTTPException(status_code=404, detail="Repository not found.")
                repo_url, commit_sha = row

        try:
            summaries = scan_repository(
                repo_id=repo_id,
                repo_url=repo_url,
                target_commit_sha=commit_sha,
                settings=request.app.state.settings,
                pool=request.app.state.pool,
            )
        except SecurityValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RepoLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except CloneError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        return [SecurityScanResponse(**s.__dict__) for s in summaries]

    @app.get("/repos/{repo_id}/scans", response_model=RepoScansResponse)
    def list_repo_scans(repo_id: UUID, request: Request) -> RepoScansResponse:
        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM repositories WHERE id = %s;", (repo_id,))
                if cur.fetchone() is None:
                    raise HTTPException(status_code=404, detail="Repository not found.")

                cur.execute(
                    """
                    SELECT
                        id, repo_id, commit_sha, scanner, scanner_version,
                        config_version, status, finding_count, duration_ms,
                        error_message, created_at
                    FROM security_scans
                    WHERE repo_id = %s
                    ORDER BY created_at DESC, id DESC;
                    """,
                    (repo_id,),
                )
                scan_rows = cur.fetchall()

                cur.execute(
                    """
                    WITH latest_scans AS (
                        SELECT DISTINCT ON (scanner) id
                        FROM security_scans
                        WHERE repo_id = %s
                        ORDER BY scanner, created_at DESC, id DESC
                    )
                    SELECT
                        f.id, f.scan_id, f.scanner, f.rule_id, f.severity, f.file_path,
                        f.start_line, f.end_line, f.commit_sha, f.raw_message,
                        f.snippet_masked, f.llm_explanation, f.llm_recommendation,
                        f.llm_model, f.created_at
                    FROM security_findings f
                    JOIN latest_scans ls ON ls.id = f.scan_id
                    ORDER BY f.created_at DESC, f.id ASC;
                    """,
                    (repo_id,),
                )
                finding_rows = cur.fetchall()

        scans = [
            SecurityScanResponse(
                scan_id=s[0],
                repo_id=s[1],
                commit_sha=s[2],
                scanner=s[3],
                scanner_version=s[4],
                config_version=s[5],
                status=s[6],
                finding_count=s[7],
                duration_ms=s[8],
                error_message=s[9],
                created_at=s[10],
            )
            for s in scan_rows
        ]
        findings = [
            SecurityFindingResponse(
                id=int(f[0]),
                scan_id=f[1],
                facts=FindingFacts(
                    scanner=f[2],
                    rule_id=f[3],
                    severity=f[4],
                    file_path=f[5],
                    start_line=int(f[6]),
                    end_line=int(f[7]),
                    commit_sha=f[8],
                    raw_message=f[9],
                    snippet_masked=f[10],
                ),
                llm_analysis=(
                    FindingLLMAnalysis(
                        explanation=f[11],
                        recommendation=f[12],
                        model=f[13] or "",
                    )
                    if f[11] and f[12]
                    else None
                ),
                created_at=f[14],
            )
            for f in finding_rows
        ]
        return RepoScansResponse(scans=scans, findings=findings)

    @app.post("/findings/{finding_id}/explain", response_model=SecurityFindingResponse)
    def explain_security_finding(finding_id: int, request: Request) -> SecurityFindingResponse:
        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        id, scan_id, scanner, rule_id, severity, file_path,
                        start_line, end_line, commit_sha, raw_message,
                        snippet_masked, created_at
                    FROM security_findings
                    WHERE id = %s;
                    """,
                    (finding_id,),
                )
                row = cur.fetchone()
                if row is None:
                    raise HTTPException(status_code=404, detail="Finding not found.")

        try:
            analysis = explain_finding(
                scanner=row[2],
                rule_id=row[3],
                severity=row[4],
                file_path=row[5],
                start_line=int(row[6]),
                end_line=int(row[7]),
                raw_message=row[9],
                snippet_masked=row[10],
                llm=request.app.state.llm_client,
            )
        except LLMConfigError as exc:
            logger.warning("LLM config error explaining finding %s: %s", finding_id, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMRateLimitError as exc:
            logger.warning("LLM rate limit hit explaining finding %s: %s", finding_id, exc)
            raise HTTPException(
                status_code=429,
                detail="Free limit reached. Please try again later.",
            ) from exc
        except LLMError as exc:
            logger.warning("LLM error explaining finding %s: %s", finding_id, exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE security_findings
                    SET llm_explanation = %s,
                        llm_recommendation = %s,
                        llm_model = %s
                    WHERE id = %s;
                    """,
                    (analysis.explanation, analysis.recommendation, analysis.model, finding_id),
                )
            conn.commit()

        return SecurityFindingResponse(
            id=int(row[0]),
            scan_id=row[1],
            facts=FindingFacts(
                scanner=row[2],
                rule_id=row[3],
                severity=row[4],
                file_path=row[5],
                start_line=int(row[6]),
                end_line=int(row[7]),
                commit_sha=row[8],
                raw_message=row[9],
                snippet_masked=row[10],
            ),
            llm_analysis=FindingLLMAnalysis(
                explanation=analysis.explanation,
                recommendation=analysis.recommendation,
                model=analysis.model,
            ),
            created_at=row[11],
        )

    # --- Phase 4: Quiz endpoints ---

    @app.post("/repos/{repo_id}/quizzes", response_model=QuizResponse)
    def create_quiz(repo_id: UUID, body: CreateQuizRequest, request: Request) -> QuizResponse:
        s: Settings = request.app.state.settings
        safe_topic = mask_secrets(body.topic.strip())

        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT commit_sha, status FROM repositories WHERE id = %s;",
                    (repo_id,),
                )
                repo_row = cur.fetchone()
                if repo_row is None:
                    raise HTTPException(status_code=404, detail="Repository not found.")
                commit_sha, status = repo_row
                if status != "ready":
                    raise HTTPException(status_code=409, detail="Repository is not ready.")

            chunks = retrieve_chunks(
                conn=conn,
                repo_id=repo_id,
                question=safe_topic,
                embedder=request.app.state.embedder,
                settings=s,
                mode=body.retrieval_mode,
                top_k=max(s.top_k_chunks, 6),
            )

        try:
            quiz = generate_quiz(
                topic=safe_topic,
                count=body.count,
                chunks=chunks,
                llm=request.app.state.llm_client,
                repo_id=repo_id,
                commit_sha=commit_sha,
            )
        except LLMConfigError as exc:
            logger.warning("LLM config error generating quiz for repo %s: %s", repo_id, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMRateLimitError as exc:
            logger.warning("LLM rate limit hit generating quiz for repo %s: %s", repo_id, exc)
            raise HTTPException(
                status_code=429,
                detail="Free limit reached. Please try again later.",
            ) from exc
        except LLMError as exc:
            logger.warning("LLM error generating quiz for repo %s: %s", repo_id, exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        question_ids = save_quiz(request.app.state.pool, quiz)
        return QuizResponse(
            quiz_id=quiz.quiz_id,
            repo_id=quiz.repo_id,
            commit_sha=quiz.commit_sha,
            topic=quiz.topic,
            requested_count=quiz.requested_count,
            accepted_count=quiz.accepted_count,
            rejected_count=quiz.rejected_count,
            prompt_tokens=quiz.prompt_tokens,
            completion_tokens=quiz.completion_tokens,
            model_name=quiz.model_name,
            questions=[
                QuizQuestionResponse(
                    id=qid,
                    question_text=q.question_text,
                    options=q.options,
                    correct_option=q.correct_option,
                    explanation=q.explanation,
                    citation=(QuizCitationResponse(**q.citation.model_dump()) if q.citation else None),
                    validation_status=q.validation_status,
                    rejection_reason=q.rejection_reason,
                )
                for qid, q in zip(question_ids, quiz.questions, strict=True)
            ],
        )

    @app.get("/repos/{repo_id}/quizzes", response_model=list[QuizResponse])
    def list_quizzes(repo_id: UUID, request: Request) -> list[QuizResponse]:
        with request.app.state.pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM repositories WHERE id = %s;", (repo_id,))
                if cur.fetchone() is None:
                    raise HTTPException(status_code=404, detail="Repository not found.")

                cur.execute(
                    """
                    SELECT
                        id, repo_id, commit_sha, topic, requested_count,
                        accepted_count, rejected_count, prompt_tokens,
                        completion_tokens, model_name, created_at
                    FROM quizzes
                    WHERE repo_id = %s
                    ORDER BY created_at DESC;
                    """,
                    (repo_id,),
                )
                quiz_rows = cur.fetchall()

                quizzes: list[QuizResponse] = []
                for qr in quiz_rows:
                    cur.execute(
                        """
                        SELECT
                            id, question_text, options, correct_option,
                            explanation, citation, validation_status, rejection_reason
                        FROM quiz_questions
                        WHERE quiz_id = %s
                        ORDER BY id ASC;
                        """,
                        (qr[0],),
                    )
                    q_rows = cur.fetchall()
                    quizzes.append(
                        QuizResponse(
                            quiz_id=qr[0],
                            repo_id=qr[1],
                            commit_sha=qr[2],
                            topic=qr[3],
                            requested_count=qr[4],
                            accepted_count=qr[5],
                            rejected_count=qr[6],
                            prompt_tokens=qr[7],
                            completion_tokens=qr[8],
                            model_name=qr[9],
                            created_at=qr[10],
                            questions=[
                                QuizQuestionResponse(
                                    id=int(q[0]),
                                    question_text=q[1],
                                    options=q[2] or {},
                                    correct_option=q[3],
                                    explanation=q[4] or "",
                                    citation=(QuizCitationResponse(**q[5]) if q[5] else None),
                                    validation_status=q[6],
                                    rejection_reason=q[7],
                                )
                                for q in q_rows
                            ],
                        )
                    )
        return quizzes

    return app


app = create_app()
