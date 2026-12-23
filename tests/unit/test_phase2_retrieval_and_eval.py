"""Unit tests for Phase 2 keyword tokenization, RRF fusion, metrics, and 40-question dataset."""

from pathlib import Path

from app.evaluation.dataset import ExpectedSource, load_eval_dataset
from app.evaluation.metrics import (
    abstention_accuracy,
    citation_accuracy,
    mean_or_none,
    recall_at_k,
    reciprocal_rank,
)
from app.evaluation.runner import judge_faithfulness
from app.llm.base import LLMResponse
from app.llm.qa import Citation
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.keyword import build_tsquery_string, extract_search_tokens
from app.retrieval.vector import RetrievedChunk


def _chunk(chunk_id: int, file_path: str, start: int = 1, end: int = 10, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        commit_sha="a" * 40,
        file_path=file_path,
        language="python",
        symbol_name=None,
        symbol_kind="function",
        start_line=start,
        end_line=end,
        content="pass",
        similarity=score,
    )


def test_extract_search_tokens_splits_camelcase_and_strips_injection():
    tokens = extract_search_tokens("How does OrderService.createOrder handle !&|:*() SQL?")
    assert "orderservice" in tokens
    assert "order" in tokens
    assert "service" in tokens
    assert "createorder" in tokens
    assert "create" in tokens
    assert "sql" in tokens
    assert "how" not in tokens
    assert "does" not in tokens
    tsq = build_tsquery_string("check !&| foo'bar")
    assert "!" not in tsq
    assert "&" not in tsq
    assert "'" not in tsq


def test_reciprocal_rank_fusion_combines_and_deduplicates():
    c1 = _chunk(1, "a.py")
    c2 = _chunk(2, "b.py")
    c3 = _chunk(3, "c.py")

    # c2 appears in both lists at rank 1 and rank 2 -> highest fused RRF score.
    fused = reciprocal_rank_fusion([[c1, c2], [c2, c3]], k=60, top_k=3)
    assert [c.chunk_id for c in fused] == [2, 1, 3]
    expected_c2 = 1.0 / 62 + 1.0 / 61
    assert abs(fused[0].similarity - expected_c2) < 1e-9


def test_metrics_recall_mrr_citation_and_abstention():
    retrieved = [
        _chunk(10, "wrong.py", 1, 10),
        _chunk(20, "auth.py", 12, 20),
        _chunk(30, "billing.py", 1, 15),
    ]
    expected = [ExpectedSource(file_path="auth.py", start_line=12, end_line=17)]

    assert recall_at_k(retrieved, expected, k=5) == 1.0
    assert recall_at_k(retrieved, expected, k=1) == 0.0
    assert reciprocal_rank(retrieved, expected, k=5) == 0.5

    good_cite = Citation(
        chunk_id=20, file_path="auth.py", start_line=12, end_line=20,
        commit_sha="a" * 40, content="def hash_password(): pass", similarity=0.8,
    )
    bad_cite = Citation(
        chunk_id=999, file_path="auth.py", start_line=12, end_line=20,
        commit_sha="a" * 40, content="fake", similarity=0.9,
    )
    assert citation_accuracy([good_cite], retrieved, expected) == 1.0
    assert citation_accuracy([bad_cite], retrieved, expected) == 0.0
    assert citation_accuracy([], retrieved, expected) == 0.0

    assert abstention_accuracy(is_unanswerable=True, abstained=True) == 1.0
    assert abstention_accuracy(is_unanswerable=True, abstained=False) == 0.0
    assert abstention_accuracy(is_unanswerable=False, abstained=False) == 1.0
    assert mean_or_none([None, None]) is None
    assert mean_or_none([1.0, None, 0.5]) == 0.75


def test_sample_40_questions_dataset_is_valid_and_grounded():
    root = Path(__file__).resolve().parent.parent.parent / "eval_data"
    ds = load_eval_dataset(root / "sample_40_questions.json")

    assert len(ds.questions) == 40
    answerable = [q for q in ds.questions if not q.is_unanswerable]
    unanswerable = [q for q in ds.questions if q.is_unanswerable]
    assert len(answerable) == 32
    assert len(unanswerable) == 8

    # Unique IDs
    assert len({q.id for q in ds.questions}) == 40

    # Every answerable expected source must exist in sample_repo within actual line bounds.
    sample_repo = root / "sample_repo"
    for q in answerable:
        assert len(q.expected_sources) >= 1, f"{q.id} missing expected_sources"
        for exp in q.expected_sources:
            src_file = sample_repo / exp.file_path
            assert src_file.is_file(), f"{q.id} points to missing file {exp.file_path}"
            total_lines = len(src_file.read_text(encoding="utf-8").splitlines())
            if exp.start_line is not None:
                assert 1 <= exp.start_line <= total_lines, f"{q.id} start_line out of range"
            if exp.end_line is not None:
                assert exp.start_line <= exp.end_line <= total_lines, f"{q.id} end_line out of range"

    for q in unanswerable:
        assert q.expected_sources == [], f"Unanswerable {q.id} should have no expected_sources"


def test_judge_faithfulness_parses_verdict_and_returns_none_on_invalid_json():
    class _JudgeLLM:
        def __init__(self, text: str):
            self.text = text

        def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
            assert json_mode is True
            assert "<untrusted_code_chunk" in user_prompt
            return LLMResponse(text=self.text, model="fake-judge")

    chunk = _chunk(1, "billing.py", 1, 5)
    assert judge_faithfulness("tax?", "0.18", [chunk], _JudgeLLM('{"faithful": true, "reason": "ok"}')) is True
    assert judge_faithfulness("tax?", "0.99", [chunk], _JudgeLLM('{"faithful": false, "reason": "wrong"}')) is False
    assert judge_faithfulness("tax?", "0.18", [chunk], _JudgeLLM("not json")) is None


def test_compare_modes_on_common_completed_questions_only():
    from app.evaluation.metrics import summarize_common_questions

    rows_by_mode = {
        "vector": [
            {"question_id": "q1", "is_unanswerable": False, "generation_status": "ok", "recalled_at_5": 1.0, "reciprocal_rank": 1.0, "citation_valid": 1.0, "faithfulness_ok": True, "abstained": False},
            {"question_id": "q2", "is_unanswerable": False, "generation_status": "ok", "recalled_at_5": 0.0, "reciprocal_rank": 0.0, "citation_valid": 0.0, "faithfulness_ok": False, "abstained": False},
            {"question_id": "q3", "is_unanswerable": True, "generation_status": "failed", "recalled_at_5": None, "reciprocal_rank": None, "citation_valid": None, "faithfulness_ok": None, "abstained": None},
        ],
        "keyword": [
            {"question_id": "q1", "is_unanswerable": False, "generation_status": "ok", "recalled_at_5": 1.0, "reciprocal_rank": 0.5, "citation_valid": 1.0, "faithfulness_ok": True, "abstained": False},
            {"question_id": "q2", "is_unanswerable": False, "generation_status": "failed", "recalled_at_5": 1.0, "reciprocal_rank": 1.0, "citation_valid": None, "faithfulness_ok": None, "abstained": None},
            {"question_id": "q3", "is_unanswerable": True, "generation_status": "ok", "recalled_at_5": None, "reciprocal_rank": None, "citation_valid": None, "faithfulness_ok": None, "abstained": True},
        ],
        "hybrid": [
            {"question_id": "q1", "is_unanswerable": False, "generation_status": "ok", "recalled_at_5": 1.0, "reciprocal_rank": 1.0, "citation_valid": 1.0, "faithfulness_ok": True, "abstained": False},
            {"question_id": "q2", "is_unanswerable": False, "generation_status": "ok", "recalled_at_5": 1.0, "reciprocal_rank": 1.0, "citation_valid": 1.0, "faithfulness_ok": True, "abstained": False},
            {"question_id": "q3", "is_unanswerable": True, "generation_status": "ok", "recalled_at_5": None, "reciprocal_rank": None, "citation_valid": None, "faithfulness_ok": None, "abstained": True},
        ],
    }

    summary = summarize_common_questions(rows_by_mode)
    # Only q1 succeeded across ALL THREE modes!
    assert summary["common_question_count"] == 1
    assert summary["common_question_ids"] == ["q1"]
    assert summary["modes"]["vector"]["recall_at_5"] == 1.0
    assert summary["modes"]["keyword"]["mrr"] == 0.5
    assert summary["modes"]["hybrid"]["citation_accuracy"] == 1.0
