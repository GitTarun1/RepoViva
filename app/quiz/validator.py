"""Strict Pydantic validation and grounding checks for generated MCQ quiz items."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from app.retrieval.vector import RetrievedChunk
from app.security import mask_secrets

VALID_OPTION_KEYS = ("A", "B", "C", "D")
_WHITESPACE_RE = re.compile(r"\s+")


class QuizCitation(BaseModel):
    """Verified citation pointing to one exact commit, file, lines, and verbatim quote."""

    chunk_id: int
    file_path: str
    start_line: int
    end_line: int
    commit_sha: str
    quote: str


class ValidatedQuizQuestion(BaseModel):
    """Normalized MCQ after Pydantic schema + citation grounding verification."""

    question_text: str
    options: dict[str, str] = Field(default_factory=dict)
    correct_option: str | None = None
    explanation: str = ""
    citation: QuizCitation | None = None
    validation_status: Literal["accepted", "rejected"]
    rejection_reason: str | None = None


class _CandidateQuestion(BaseModel):
    question_text: str = Field(..., min_length=1)
    options: dict[str, str]
    correct_option: str
    explanation: str = Field(..., min_length=1)
    cited_chunk_id: int
    evidence_quote: str = Field(..., min_length=1)


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def validate_quiz_question(
    raw_item: object,
    retrieved_chunks: list[RetrievedChunk],
) -> ValidatedQuizQuestion:
    """Validate one raw LLM question dict; reject with explicit reason if unsupported."""
    chunks_by_id = {c.chunk_id: c for c in retrieved_chunks}

    fallback_text = ""
    if isinstance(raw_item, dict):
        fallback_text = mask_secrets(str(raw_item.get("question_text") or "").strip())

    try:
        candidate = _CandidateQuestion.model_validate(raw_item)
    except Exception as exc:  # noqa: BLE001
        return ValidatedQuizQuestion(
            question_text=fallback_text or "[invalid question]",
            validation_status="rejected",
            rejection_reason=f"Pydantic schema validation failed: {type(exc).__name__}",
        )

    safe_question = mask_secrets(candidate.question_text.strip())
    safe_explanation = mask_secrets(candidate.explanation.strip())
    safe_options = {str(k).strip().upper(): mask_secrets(str(v).strip()) for k, v in candidate.options.items()}
    correct_key = candidate.correct_option.strip().upper()

    # Check exact A/B/C/D options, non-empty, and distinct.
    if tuple(sorted(safe_options.keys())) != VALID_OPTION_KEYS:
        return ValidatedQuizQuestion(
            question_text=safe_question,
            options=safe_options,
            correct_option=correct_key or None,
            explanation=safe_explanation,
            validation_status="rejected",
            rejection_reason="Options must contain exactly keys A, B, C, and D.",
        )

    if any(not safe_options[k] for k in VALID_OPTION_KEYS):
        return ValidatedQuizQuestion(
            question_text=safe_question,
            options=safe_options,
            correct_option=correct_key or None,
            explanation=safe_explanation,
            validation_status="rejected",
            rejection_reason="All four options (A-D) must be non-empty.",
        )

    if len({_normalize_ws(safe_options[k]) for k in VALID_OPTION_KEYS}) < 4:
        return ValidatedQuizQuestion(
            question_text=safe_question,
            options=safe_options,
            correct_option=correct_key or None,
            explanation=safe_explanation,
            validation_status="rejected",
            rejection_reason="Options A-D must be distinct.",
        )

    if correct_key not in VALID_OPTION_KEYS:
        return ValidatedQuizQuestion(
            question_text=safe_question,
            options=safe_options,
            correct_option=correct_key or None,
            explanation=safe_explanation,
            validation_status="rejected",
            rejection_reason=f"correct_option must be one of A, B, C, D (got {correct_key!r}).",
        )

    chunk = chunks_by_id.get(candidate.cited_chunk_id)
    if chunk is None:
        return ValidatedQuizQuestion(
            question_text=safe_question,
            options=safe_options,
            correct_option=correct_key,
            explanation=safe_explanation,
            validation_status="rejected",
            rejection_reason=f"cited_chunk_id {candidate.cited_chunk_id} was not in retrieved chunks.",
        )

    safe_quote = mask_secrets(candidate.evidence_quote.strip())
    norm_quote = _normalize_ws(safe_quote)
    norm_content = _normalize_ws(chunk.content)
    if len(norm_quote) < 6 or norm_quote not in norm_content:
        return ValidatedQuizQuestion(
            question_text=safe_question,
            options=safe_options,
            correct_option=correct_key,
            explanation=safe_explanation,
            validation_status="rejected",
            rejection_reason="evidence_quote does not appear verbatim inside the cited code chunk.",
        )

    return ValidatedQuizQuestion(
        question_text=safe_question,
        options=safe_options,
        correct_option=correct_key,
        explanation=safe_explanation,
        citation=QuizCitation(
            chunk_id=chunk.chunk_id,
            file_path=chunk.file_path,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            commit_sha=chunk.commit_sha,
            quote=safe_quote,
        ),
        validation_status="accepted",
        rejection_reason=None,
    )
