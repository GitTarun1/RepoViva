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


def _row_completed(row: dict) -> bool:
    return row.get("generation_status") in ("ok", "skipped")


def summarize_common_questions(rows_by_mode: dict[str, list[dict]]) -> dict:
    """Compare retrieval modes strictly on questions completed by ALL provided modes."""
    if not rows_by_mode:
        return {"common_question_count": 0, "common_question_ids": [], "modes": {}}

    id_sets: list[set[str]] = []
    indexed_by_mode: dict[str, dict[str, dict]] = {}
    for mode, rows in rows_by_mode.items():
        completed = {str(r["question_id"]): r for r in rows if _row_completed(r)}
        indexed_by_mode[mode] = completed
        id_sets.append(set(completed.keys()))

    common_ids = sorted(set.intersection(*id_sets)) if id_sets else []
    modes_summary: dict[str, dict[str, float | None]] = {}

    for mode, by_id in indexed_by_mode.items():
        subset = [by_id[qid] for qid in common_ids]
        answerable = [r for r in subset if not r.get("is_unanswerable")]
        recalls = [r.get("recalled_at_5") for r in answerable]
        rrs = [r.get("reciprocal_rank") for r in answerable]
        citations = [r.get("citation_valid") for r in answerable]
        faith = [
            (1.0 if r["faithfulness_ok"] else 0.0)
            for r in answerable
            if r.get("faithfulness_ok") is not None
        ]
        abstentions = [
            abstention_accuracy(bool(r.get("is_unanswerable")), bool(r["abstained"]))
            for r in subset
            if r.get("abstained") is not None
        ]
        modes_summary[mode] = {
            "recall_at_5": mean_or_none(recalls),
            "mrr": mean_or_none(rrs),
            "citation_accuracy": mean_or_none(citations),
            "faithfulness_score": mean_or_none(faith),
            "abstention_accuracy": mean_or_none(abstentions),
        }

    return {
        "common_question_count": len(common_ids),
        "common_question_ids": common_ids,
        "modes": modes_summary,
    }
