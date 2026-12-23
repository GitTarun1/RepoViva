"""Hybrid retrieval combining vector and keyword search via Reciprocal Rank Fusion (RRF)."""

from dataclasses import replace
from uuid import UUID

import psycopg

from app.retrieval.keyword import search_keyword_chunks
from app.retrieval.vector import RetrievedChunk, search_similar_chunks


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked chunk lists using RRF: sum(1 / (k + rank_i))."""
    scores: dict[int, float] = {}
    by_id: dict[int, RetrievedChunk] = {}

    for chunks in ranked_lists:
        for rank, chunk in enumerate(chunks, start=1):
            cid = chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in by_id:
                by_id[cid] = chunk

    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return [replace(by_id[cid], similarity=score) for cid, score in ordered]


def search_hybrid_chunks(
    conn: psycopg.Connection,
    repo_id: UUID,
    question: str,
    query_embedding: list[float],
    top_k: int = 5,
    rrf_k: int = 60,
    candidate_multiplier: int = 3,
    min_vector_similarity: float = 0.0,
) -> list[RetrievedChunk]:
    """Run vector + keyword search and fuse their rankings with RRF."""
    candidate_limit = max(top_k * candidate_multiplier, 15)
    vector_hits = search_similar_chunks(
        conn=conn,
        repo_id=repo_id,
        query_embedding=query_embedding,
        top_k=candidate_limit,
        min_similarity=min_vector_similarity,
    )
    keyword_hits = search_keyword_chunks(
        conn=conn,
        repo_id=repo_id,
        question=question,
        top_k=candidate_limit,
    )
    return reciprocal_rank_fusion(
        ranked_lists=[vector_hits, keyword_hits],
        k=rrf_k,
        top_k=top_k,
    )
