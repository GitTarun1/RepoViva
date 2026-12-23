"""FastAPI entrypoint exposing RepoViva Phase 1 endpoints."""

from contextlib import asynccontextmanager
import json
import logging
import time
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from psycopg_pool import ConnectionPool

from app.api.schemas import (
    AskRequest,
    AskResponse,
    CitationResponse,
    CreateRepoRequest,
    HealthResponse,
    IndexingErrorResponse,
    RepoDetailResponse,
    RepoSummaryResponse,
)
from app.config import Settings, get_settings
from app.db import create_pool, run_migrations
from app.indexing.embedder import Embedder, LocalSentenceTransformerEmbedder
from app.indexing.pipeline import IndexingTimeoutError, index_repository
from app.ingestion.cloner import CloneError
from app.ingestion.filters import RepoLimitError
from app.llm.base import LLMClient, LLMConfigError, LLMError
from app.llm.groq import GroqClient
from app.llm.qa import answer_question
from app.retrieval.vector import search_similar_chunks
from app.security import SecurityValidationError, mask_secrets

logger = logging.getLogger(__name__)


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
        description="Phase 1 (Ask): safely index a public GitHub repo and ask cited questions.",
        version="0.1.0",
        lifespan=lifespan,
    )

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
            already_indexed=summary.already_indexed,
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
                    "SELECT commit_sha, status FROM repositories WHERE id = %s;",
                    (repo_id,),
                )
                repo_row = cur.fetchone()
                if repo_row is None:
                    raise HTTPException(status_code=404, detail="Repository not found.")
                commit_sha, status = repo_row
                if status != "ready":
                    raise HTTPException(
                        status_code=409,
                        detail=f"Repository is not ready for queries (status={status}).",
                    )

            retrieval_start = time.monotonic()
            query_vector = request.app.state.embedder.embed_query(safe_question)
            chunks = search_similar_chunks(
                conn=conn,
                repo_id=repo_id,
                query_embedding=query_vector,
                top_k=s.top_k_chunks,
                min_similarity=s.min_similarity_score,
            )
            retrieval_latency_ms = int((time.monotonic() - retrieval_start) * 1000)

        try:
            result = answer_question(
                question=safe_question,
                chunks=chunks,
                llm=request.app.state.llm_client,
            )
        except LLMConfigError as exc:
            logger.warning("LLM config error for repo %s: %s", repo_id, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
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
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb, 'vector', %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        repo_id,
                        commit_sha,
                        safe_question,
                        result.answer,
                        result.abstained,
                        json.dumps(citation_records),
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
            retrieval_mode="vector",
            retrieval_latency_ms=retrieval_latency_ms,
            llm_latency_ms=result.llm_latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            model=result.model,
        )

    return app


app = create_app()
