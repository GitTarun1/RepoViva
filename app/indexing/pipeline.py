"""End-to-end Phase 1 ingestion + masking + chunking + embedding + DB storage pipeline."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
import hashlib
import time
from typing import Callable
from uuid import UUID, uuid4

from psycopg_pool import ConnectionPool

from app.config import Settings
from app.indexing.chunker import chunk_source_code
from app.indexing.embedder import Embedder
from app.indexing.graph import (
    ExtractedEdge,
    StoredChunkRef,
    extract_code_edges,
    resolve_target_chunk_id,
)
from app.ingestion.cloner import ClonedRepo, CloneError, clone_repository
from app.ingestion.filters import FileSkipError, RepoLimitError, discover_source_files
from app.security import SecurityValidationError, mask_secrets, redact_log_message

ClonerFn = Callable[[str, Settings], AbstractContextManager[ClonedRepo]]


@dataclass(frozen=True)
class IndexSummary:
    """Summary returned after indexing a repository."""

    repo_id: UUID
    url: str
    owner: str
    name: str
    commit_sha: str
    status: str
    file_count: int
    chunk_count: int
    total_bytes: int
    indexing_duration_ms: int
    error_count: int
    edge_count: int = 0
    already_indexed: bool = False


class IndexingTimeoutError(TimeoutError):
    """Raised when indexing exceeds INDEX_TIMEOUT_SECONDS."""


def _hash_content(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check_deadline(start_time: float, timeout_seconds: int) -> None:
    if time.monotonic() - start_time > timeout_seconds:
        raise IndexingTimeoutError(
            f"Indexing exceeded max timeout ({timeout_seconds}s)."
        )


def _insert_errors(
    cur,
    repo_id: UUID,
    errors: list[FileSkipError],
) -> None:
    for err in errors:
        cur.execute(
            """
            INSERT INTO indexing_errors (repo_id, file_path, stage, error_type, message)
            VALUES (%s, %s, %s, %s, %s);
            """,
            (
                repo_id,
                err.file_path,
                err.stage,
                err.error_type,
                redact_log_message(err.message),
            ),
        )


def index_repository(
    raw_url: str,
    settings: Settings,
    pool: ConnectionPool,
    embedder: Embedder,
    cloner: ClonerFn = clone_repository,
) -> IndexSummary:
    """Safely clone, mask, chunk, embed, and store a GitHub repository at one exact commit."""
    start = time.monotonic()
    repo_id: UUID | None = None

    with cloner(raw_url, settings) as cloned:
        canonical_url = cloned.parsed_url.canonical_url
        owner = cloned.parsed_url.owner
        name = cloned.parsed_url.name
        commit_sha = cloned.commit_sha

        # Return immediately if this exact (url, commit_sha) is already indexed cleanly.
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, status, file_count, chunk_count, total_bytes, indexing_duration_ms
                    FROM repositories
                    WHERE url = %s AND commit_sha = %s;
                    """,
                    (canonical_url, commit_sha),
                )
                existing = cur.fetchone()
                if existing and existing[1] == "ready":
                    existing_id = existing[0]
                    cur.execute(
                        "SELECT COUNT(*) FROM indexing_errors WHERE repo_id = %s;",
                        (existing_id,),
                    )
                    error_count = int(cur.fetchone()[0])
                    return IndexSummary(
                        repo_id=existing_id,
                        url=canonical_url,
                        owner=owner,
                        name=name,
                        commit_sha=commit_sha,
                        status="ready",
                        file_count=existing[2],
                        chunk_count=existing[3],
                        total_bytes=existing[4],
                        indexing_duration_ms=existing[5] or 0,
                        error_count=error_count,
                        already_indexed=True,
                    )

                if existing:
                    repo_id = existing[0]
                    cur.execute("DELETE FROM code_chunks WHERE repo_id = %s;", (repo_id,))
                    cur.execute("DELETE FROM indexing_errors WHERE repo_id = %s;", (repo_id,))
                    cur.execute(
                        """
                        UPDATE repositories
                        SET status = 'indexing', error_message = NULL, updated_at = now()
                        WHERE id = %s;
                        """,
                        (repo_id,),
                    )
                else:
                    repo_id = uuid4()
                    cur.execute(
                        """
                        INSERT INTO repositories (id, url, owner, name, commit_sha, status)
                        VALUES (%s, %s, %s, %s, %s, 'indexing');
                        """,
                        (repo_id, canonical_url, owner, name, commit_sha),
                    )
            conn.commit()

        errors: list[FileSkipError] = []
        try:
            _check_deadline(start, settings.index_timeout_seconds)
            source_files, skip_errors, total_bytes = discover_source_files(
                cloned.path,
                settings,
                symlink_paths=cloned.symlink_paths,
            )
            errors.extend(skip_errors)

            masked_chunks = []
            extracted_edges: list[ExtractedEdge] = []
            for src_file in source_files:
                _check_deadline(start, settings.index_timeout_seconds)
                try:
                    raw_text = src_file.path.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    errors.append(
                        FileSkipError(src_file.rel_path, "parse", "read_error", str(exc))
                    )
                    continue

                try:
                    raw_chunks = chunk_source_code(
                        file_path=src_file.rel_path,
                        language=src_file.language,
                        source_text=raw_text,
                        max_lines=settings.max_chunk_lines,
                    )
                    extracted_edges.extend(
                        extract_code_edges(
                            file_path=src_file.rel_path,
                            language=src_file.language,
                            source_text=raw_text,
                            chunks=raw_chunks,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(
                        FileSkipError(src_file.rel_path, "parse", type(exc).__name__, str(exc))
                    )
                    continue

                # Mask secrets BEFORE embedding or storing any chunk text.
                for chunk in raw_chunks:
                    safe_content = mask_secrets(chunk.content)
                    masked_chunks.append((chunk, safe_content))

            _check_deadline(start, settings.index_timeout_seconds)
            embedding_inputs = [
                f"{chunk.file_path} | {chunk.symbol_name or ''}\n{safe_content}"
                for chunk, safe_content in masked_chunks
            ]
            vectors = embedder.embed_documents(embedding_inputs) if embedding_inputs else []
            if len(vectors) != len(masked_chunks):
                raise RuntimeError("Embedder returned a different number of vectors than chunks.")

            duration_ms = int((time.monotonic() - start) * 1000)

            stored_chunk_refs: list[StoredChunkRef] = []
            chunk_id_by_key: dict[tuple[str, int], int] = {}
            with pool.connection() as conn:
                with conn.cursor() as cur:
                    for (chunk, safe_content), vector in zip(masked_chunks, vectors, strict=True):
                        cur.execute(
                            """
                            INSERT INTO code_chunks (
                                repo_id, commit_sha, file_path, language,
                                symbol_name, symbol_kind, start_line, end_line,
                                content, content_hash, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            RETURNING id;
                            """,
                            (
                                repo_id,
                                commit_sha,
                                chunk.file_path,
                                chunk.language,
                                chunk.symbol_name,
                                chunk.symbol_kind,
                                chunk.start_line,
                                chunk.end_line,
                                safe_content,
                                _hash_content(safe_content),
                                vector,
                            ),
                        )
                        new_chunk_id = int(cur.fetchone()[0])
                        chunk_id_by_key[(chunk.file_path, chunk.start_line)] = new_chunk_id
                        stored_chunk_refs.append(
                            StoredChunkRef(
                                chunk_id=new_chunk_id,
                                file_path=chunk.file_path,
                                start_line=chunk.start_line,
                                symbol_name=chunk.symbol_name,
                            )
                        )

                    edge_count = 0
                    for edge in extracted_edges:
                        src_id = chunk_id_by_key.get((edge.source_file_path, edge.source_start_line))
                        if src_id is None:
                            continue
                        tgt_id = resolve_target_chunk_id(
                            target_symbol=edge.target_symbol,
                            source_file_path=edge.source_file_path,
                            source_chunk_id=src_id,
                            chunk_refs=stored_chunk_refs,
                        )
                        cur.execute(
                            """
                            INSERT INTO code_edges (
                                repo_id, commit_sha, source_chunk_id,
                                target_symbol, target_chunk_id, edge_kind, line_number
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s);
                            """,
                            (
                                repo_id,
                                commit_sha,
                                src_id,
                                edge.target_symbol,
                                tgt_id,
                                edge.edge_kind,
                                edge.line_number,
                            ),
                        )
                        edge_count += 1

                    _insert_errors(cur, repo_id, errors)
                    cur.execute(
                        """
                        UPDATE repositories
                        SET status = 'ready',
                            file_count = %s,
                            chunk_count = %s,
                            total_bytes = %s,
                            error_message = NULL,
                            indexing_duration_ms = %s,
                            updated_at = now()
                        WHERE id = %s;
                        """,
                        (len(source_files), len(masked_chunks), total_bytes, duration_ms, repo_id),
                    )
                conn.commit()

            return IndexSummary(
                repo_id=repo_id,
                url=canonical_url,
                owner=owner,
                name=name,
                commit_sha=commit_sha,
                status="ready",
                file_count=len(source_files),
                chunk_count=len(masked_chunks),
                total_bytes=total_bytes,
                indexing_duration_ms=duration_ms,
                error_count=len(errors),
                edge_count=edge_count,
            )
        except (RepoLimitError, IndexingTimeoutError, SecurityValidationError, CloneError, Exception) as exc:
            duration_ms = int((time.monotonic() - start) * 1000)
            redacted = redact_log_message(str(exc))
            stage = "filter" if isinstance(exc, RepoLimitError) else "embed" if "Embed" in str(exc) else "store"
            if repo_id is not None:
                with pool.connection() as conn:
                    with conn.cursor() as cur:
                        _insert_errors(cur, repo_id, errors)
                        cur.execute(
                            """
                            INSERT INTO indexing_errors (repo_id, file_path, stage, error_type, message)
                            VALUES (%s, NULL, %s, %s, %s);
                            """,
                            (repo_id, stage, type(exc).__name__, redacted),
                        )
                        cur.execute(
                            """
                            UPDATE repositories
                            SET status = 'failed',
                                error_message = %s,
                                indexing_duration_ms = %s,
                                updated_at = now()
                            WHERE id = %s;
                            """,
                            (redacted, duration_ms, repo_id),
                        )
                    conn.commit()
            raise
