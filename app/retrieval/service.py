"""Shared retrieval dispatcher for vector, keyword, and hybrid search modes."""

from typing import Literal
from uuid import UUID

import psycopg

from app.config import Settings
from app.indexing.embedder import Embedder
from app.retrieval.graph import search_hybrid_graph_chunks
from app.retrieval.hybrid import search_hybrid_chunks
from app.retrieval.keyword import search_keyword_chunks
from app.retrieval.vector import RetrievedChunk, search_similar_chunks

RetrievalMode = Literal["vector", "keyword", "hybrid", "hybrid_graph"]


def retrieve_chunks(
    conn: psycopg.Connection,
    repo_id: UUID,
    question: str,
    embedder: Embedder,
    settings: Settings,
    mode: RetrievalMode = "vector",
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Dispatch retrieval across Phase 1 vector, Phase 2 keyword, or Phase 2 hybrid RRF."""
    k = top_k if top_k is not None else settings.top_k_chunks

    if mode == "vector":
        query_vector = embedder.embed_query(question)
        return search_similar_chunks(
            conn=conn,
            repo_id=repo_id,
            query_embedding=query_vector,
            top_k=k,
            min_similarity=settings.min_similarity_score,
        )
    if mode == "keyword":
        return search_keyword_chunks(
            conn=conn,
            repo_id=repo_id,
            question=question,
            top_k=k,
        )
    if mode == "hybrid":
        query_vector = embedder.embed_query(question)
        return search_hybrid_chunks(
            conn=conn,
            repo_id=repo_id,
            question=question,
            query_embedding=query_vector,
            top_k=k,
            rrf_k=settings.rrf_k,
            candidate_multiplier=settings.hybrid_candidate_multiplier,
            min_vector_similarity=max(0.0, settings.min_similarity_score - 0.1),
        )
    if mode == "hybrid_graph":
        query_vector = embedder.embed_query(question)
        return search_hybrid_graph_chunks(
            conn=conn,
            repo_id=repo_id,
            question=question,
            query_embedding=query_vector,
            top_k=k,
            rrf_k=settings.rrf_k,
            candidate_multiplier=settings.hybrid_candidate_multiplier,
            min_vector_similarity=max(0.0, settings.min_similarity_score - 0.1),
            neighbor_weight=settings.graph_neighbor_weight,
        )
    raise ValueError(f"Unsupported retrieval mode: {mode!r}")
