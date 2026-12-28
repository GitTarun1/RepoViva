"""End-to-end ingestion + masking + chunking + embedding + DB storage pipeline."""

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
from app.ingestion.cloner import ClonedRepo, CloneError, clone_repository
from app.ingestion.filters import (
    FileSkipError,
    RepoLimitError,
    build_file_tree,
    discover_source_files,
)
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

        # Always rebuild existing repos at the same commit so newly supported files/trees get indexed.
        rebuilding_ready_repo = False
        with pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, status
                    FROM repositories
                    WHERE url = %s AND commit_sha = %s;
                    """,
                    (canonical_url, commit_sha),
                )
                existing = cur.fetchone()
                if existing:
                    repo_id = existing[0]
                    rebuilding_ready_repo = existing[1] == "ready"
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
            file_tree = mask_secrets(
                build_file_tree(
                    cloned.path,
                    symlink_paths=cloned.symlink_paths,
                )
            )

            masked_chunks = []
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

            with pool.connection() as conn:
                with conn.cursor() as cur:
                    if existing:
                        cur.execute("DELETE FROM code_chunks WHERE repo_id = %s;", (repo_id,))
                        cur.execute("DELETE FROM indexing_errors WHERE repo_id = %s;", (repo_id,))

                    for (chunk, safe_content), vector in zip(masked_chunks, vectors, strict=True):
                        cur.execute(
                            """
                            INSERT INTO code_chunks (
                                repo_id, commit_sha, file_path, language,
                                symbol_name, symbol_kind, start_line, end_line,
                                content, content_hash, embedding
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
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

                    _insert_errors(cur, repo_id, errors)
                    cur.execute(
                        """
                        UPDATE repositories
                        SET status = 'ready',
                            file_count = %s,
                            chunk_count = %s,
                            total_bytes = %s,
                            file_tree = %s,
                            error_message = NULL,
                            indexing_duration_ms = %s,
                            updated_at = now()
                        WHERE id = %s;
                        """,
                        (
                            len(source_files),
                            len(masked_chunks),
                            total_bytes,
                            file_tree,
                            duration_ms,
                            repo_id,
                        ),
                    )
                    # Only after the new commit succeeds, remove older versions of this repo
                    # (ON DELETE CASCADE removes their scans, quizzes, chunks, and logs).
                    cur.execute(
                        "DELETE FROM repositories WHERE url = %s AND id <> %s;",
                        (canonical_url, repo_id),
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
                        next_status = "ready" if rebuilding_ready_repo else "failed"
                        cur.execute(
                            """
                            UPDATE repositories
                            SET status = %s,
                                error_message = %s,
                                indexing_duration_ms = %s,
                                updated_at = now()
                            WHERE id = %s;
                            """,
                            (next_status, redacted, duration_ms, repo_id),
                        )
                    conn.commit()
            raise
