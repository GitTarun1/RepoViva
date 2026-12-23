"""Graph-expanded retrieval: Hybrid RRF seeds + 1-hop call/inheritance neighbors from PostgreSQL."""

from dataclasses import replace
from uuid import UUID

import psycopg

from app.retrieval.hybrid import search_hybrid_chunks
from app.retrieval.vector import RetrievedChunk


def expand_chunks_with_graph(
    conn: psycopg.Connection,
    repo_id: UUID,
    seed_chunks: list[RetrievedChunk],
    top_k: int = 5,
    neighbor_weight: float = 0.35,
) -> list[RetrievedChunk]:
    """Expand hybrid seed chunks with 1-hop resolved callers/callees and keep top_k total."""
    if not seed_chunks:
        return []

    seed_scores: dict[int, float] = {c.chunk_id: c.similarity for c in seed_chunks}
    seed_ids = list(seed_scores.keys())

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT source_chunk_id, target_chunk_id
            FROM code_edges
            WHERE repo_id = %s
              AND target_chunk_id IS NOT NULL
              AND (source_chunk_id = ANY(%s) OR target_chunk_id = ANY(%s));
            """,
            (repo_id, seed_ids, seed_ids),
        )
        edge_rows = cur.fetchall()

    neighbor_scores: dict[int, float] = {}
    for src_id, tgt_id in edge_rows:
        src_id = int(src_id)
        tgt_id = int(tgt_id)
        if src_id in seed_scores and tgt_id not in seed_scores:
            score = seed_scores[src_id] * neighbor_weight
            if score > neighbor_scores.get(tgt_id, -1.0):
                neighbor_scores[tgt_id] = score
        elif tgt_id in seed_scores and src_id not in seed_scores:
            score = seed_scores[tgt_id] * neighbor_weight
            if score > neighbor_scores.get(src_id, -1.0):
                neighbor_scores[src_id] = score

    if not neighbor_scores:
        return seed_chunks[:top_k]

    neighbor_ids = sorted(
        neighbor_scores.keys(),
        key=lambda cid: (-neighbor_scores[cid], cid),
    )
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT
                id, commit_sha, file_path, language, symbol_name,
                symbol_kind, start_line, end_line, content
            FROM code_chunks
            WHERE repo_id = %s AND id = ANY(%s);
            """,
            (repo_id, neighbor_ids),
        )
        rows = cur.fetchall()

    by_id = {
        int(row[0]): RetrievedChunk(
            chunk_id=int(row[0]),
            commit_sha=row[1],
            file_path=row[2],
            language=row[3],
            symbol_name=row[4],
            symbol_kind=row[5],
            start_line=int(row[6]),
            end_line=int(row[7]),
            content=row[8],
            similarity=neighbor_scores[int(row[0])],
        )
        for row in rows
    }

    # Combine seeds and graph neighbors, keeping the top_k highest-scoring unique chunks.
    combined: dict[int, RetrievedChunk] = {c.chunk_id: c for c in seed_chunks}
    for cid, chunk in by_id.items():
        if cid not in combined:
            combined[cid] = replace(chunk, similarity=neighbor_scores[cid])

    ranked = sorted(combined.values(), key=lambda c: (-c.similarity, c.chunk_id))
    return ranked[:top_k]


def search_hybrid_graph_chunks(
    conn: psycopg.Connection,
    repo_id: UUID,
    question: str,
    query_embedding: list[float],
    top_k: int = 5,
    rrf_k: int = 60,
    candidate_multiplier: int = 3,
    min_vector_similarity: float = 0.0,
    neighbor_weight: float = 0.35,
) -> list[RetrievedChunk]:
    """Run hybrid RRF retrieval and expand with 1-hop code_edges neighbors."""
    # Take slightly smaller seed pool only when top_k >= 3 so strong 1-hop neighbors can enter top_k.
    seed_k = max(2, top_k - 1) if top_k >= 3 else top_k
    seeds = search_hybrid_chunks(
        conn=conn,
        repo_id=repo_id,
        question=question,
        query_embedding=query_embedding,
        top_k=seed_k,
        rrf_k=rrf_k,
        candidate_multiplier=candidate_multiplier,
        min_vector_similarity=min_vector_similarity,
    )
    expanded = expand_chunks_with_graph(
        conn=conn,
        repo_id=repo_id,
        seed_chunks=seeds,
        top_k=top_k,
        neighbor_weight=neighbor_weight,
    )
    # If graph added fewer than needed to fill top_k, backfill from full hybrid ranking.
    if len(expanded) < top_k:
        existing_ids = {c.chunk_id for c in expanded}
        full_hybrid = search_hybrid_chunks(
            conn=conn,
            repo_id=repo_id,
            question=question,
            query_embedding=query_embedding,
            top_k=top_k,
            rrf_k=rrf_k,
            candidate_multiplier=candidate_multiplier,
            min_vector_similarity=min_vector_similarity,
        )
        for chunk in full_hybrid:
            if chunk.chunk_id not in existing_ids:
                expanded.append(chunk)
                existing_ids.add(chunk.chunk_id)
                if len(expanded) >= top_k:
                    break
    return expanded[:top_k]
