"""Pure evaluation metric helpers: Recall@5, MRR, citation accuracy, abstention."""

from collections.abc import Sequence

from app.evaluation.dataset import ExpectedSource
from app.llm.qa import Citation
from app.retrieval.vector import RetrievedChunk


def _ranges_overlap(
    a_start: int,
    a_end: int,
    b_start: int | None,
    b_end: int | None,
) -> bool:
    if b_start is None and b_end is None:
        return True
    lo = b_start if b_start is not None else 1
    hi = b_end if b_end is not None else a_end
    return a_start <= hi and lo <= a_end


def matches_expected_source(
    file_path: str,
    start_line: int,
    end_line: int,
    expected: ExpectedSource,
) -> bool:
    """Return True when file_path matches and line ranges overlap (if specified)."""
    if file_path.replace("\\", "/") != expected.file_path.replace("\\", "/"):
        return False
    return _ranges_overlap(start_line, end_line, expected.start_line, expected.end_line)


def _chunk_matches_any(chunk: RetrievedChunk, expected_sources: Sequence[ExpectedSource]) -> bool:
    return any(
        matches_expected_source(chunk.file_path, chunk.start_line, chunk.end_line, exp)
        for exp in expected_sources
    )


def recall_at_k(
    retrieved: Sequence[RetrievedChunk],
    expected_sources: Sequence[ExpectedSource],
    k: int = 5,
) -> float:
    """Return 1.0 if at least one expected source appears in top-k results, else 0.0."""
    if not expected_sources:
        return 0.0
    for chunk in retrieved[:k]:
        if _chunk_matches_any(chunk, expected_sources):
            return 1.0
    return 0.0


def reciprocal_rank(
    retrieved: Sequence[RetrievedChunk],
    expected_sources: Sequence[ExpectedSource],
    k: int = 5,
) -> float:
    """Return 1/rank (1-indexed) of the first matching expected source in top-k, else 0.0."""
    if not expected_sources:
        return 0.0
    for rank, chunk in enumerate(retrieved[:k], start=1):
        if _chunk_matches_any(chunk, expected_sources):
            return 1.0 / rank
    return 0.0


def citation_accuracy(
    citations: Sequence[Citation],
    retrieved: Sequence[RetrievedChunk],
    expected_sources: Sequence[ExpectedSource],
) -> float:
    """Return 1.0 if all citations came from retrieved chunks and at least one matches expected."""
    if not citations or not expected_sources:
        return 0.0
    retrieved_ids = {c.chunk_id for c in retrieved}
    if not all(c.chunk_id in retrieved_ids for c in citations):
        return 0.0
    return 1.0 if any(
        matches_expected_source(c.file_path, c.start_line, c.end_line, exp)
        for c in citations
        for exp in expected_sources
    ) else 0.0


def abstention_accuracy(is_unanswerable: bool, abstained: bool) -> float:
    """Return 1.0 if abstention decision matches whether the question is unanswerable."""
    return 1.0 if is_unanswerable == abstained else 0.0


def mean_or_none(values: Sequence[float | None]) -> float | None:
    """Average non-None values; return None when empty (never fabricate 0.0 or 1.0)."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)
