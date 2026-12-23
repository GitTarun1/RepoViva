"""pgvector cosine similarity search over commit-pinned code chunks."""

from dataclasses import dataclass
from uuid import UUID

import psycopg


@dataclass(frozen=True)
class RetrievedChunk:
    """A code chunk returned by similarity search with its cosine similarity score."""

    chunk_id: int
    commit_sha: str
    file_path: str
    language: str
    symbol_name: str | None
    symbol_kind: str
    start_line: int
    end_line: int
    content: str
    similarity: float


def search_similar_chunks(
    conn: psycopg.Connection,
    repo_id: UUID,
    query_embedding: list[float],
    top_k: int = 5,
    min_similarity: float = 0.25,
) -> list[RetrievedChunk]:
    """Return top_k chunks for repo_id ordered by pgvector cosine distance (<=>)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                id,
                commit_sha,
                file_path,
                language,
                symbol_name,
                symbol_kind,
                start_line,
                end_line,
                content,
                1 - (embedding <=> %s::vector) AS similarity
            FROM code_chunks
            WHERE repo_id = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
            """,
            (query_embedding, repo_id, query_embedding, top_k),
        )
        rows = cur.fetchall()

    results: list[RetrievedChunk] = []
    for row in rows:
        similarity = float(row[9])
        if similarity < min_similarity:
            continue
        results.append(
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
                similarity=similarity,
            )
        )
    return results
