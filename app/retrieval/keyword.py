"""PostgreSQL Full-Text Search (keyword) retrieval over commit-pinned code chunks."""

import re
from uuid import UUID

import psycopg

from app.retrieval.vector import RetrievedChunk

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that",
        "the", "this", "to", "what", "when", "where", "which", "who", "why", "with",
    }
)
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ALNUM_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def extract_search_tokens(question: str, max_terms: int = 20) -> list[str]:
    """Tokenize a question safely into lowercase alphanumeric terms for PostgreSQL tsquery."""
    if not question:
        return []

    raw_tokens = _ALNUM_TOKEN_RE.findall(question)
    tokens: list[str] = []
    seen: set[str] = set()

    for raw in raw_tokens:
        # Include camelCase split pieces as well as the full lowercased identifier.
        expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", raw).split()
        candidates = [raw.lower()]
        if len(expanded) > 1:
            candidates.extend(part.lower() for part in expanded)

        for cand in candidates:
            if len(cand) < 2 or cand in _STOPWORDS or cand in seen:
                continue
            if not cand.isalnum():
                continue
            seen.add(cand)
            tokens.append(cand)
            if len(tokens) >= max_terms:
                return tokens

    return tokens


def build_tsquery_string(question: str) -> str:
    """Build a safe OR-joined PostgreSQL tsquery string (strictly alphanumeric terms)."""
    tokens = extract_search_tokens(question)
    return " | ".join(tokens)


def search_keyword_chunks(
    conn: psycopg.Connection,
    repo_id: UUID,
    question: str,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Return top_k chunks for repo_id ranked by PostgreSQL FTS ts_rank_cd."""
    tsquery_str = build_tsquery_string(question)
    if not tsquery_str:
        return []

    with conn.cursor() as cur:
        cur.execute(
            """
            WITH q AS (SELECT to_tsquery('simple', %s) AS query)
            SELECT
                c.id,
                c.commit_sha,
                c.file_path,
                c.language,
                c.symbol_name,
                c.symbol_kind,
                c.start_line,
                c.end_line,
                c.content,
                ts_rank_cd(c.search_tsv, q.query) AS score
            FROM code_chunks c, q
            WHERE c.repo_id = %s
              AND c.search_tsv @@ q.query
            ORDER BY score DESC, c.id ASC
            LIMIT %s;
            """,
            (tsquery_str, repo_id, top_k),
        )
        rows = cur.fetchall()

    return [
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
            similarity=float(row[9]),
        )
        for row in rows
    ]
