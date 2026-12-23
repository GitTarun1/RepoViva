"""Unit tests for Phase 4 MCQ Pydantic validation, citation verification, and quiz generator."""

import json
from uuid import uuid4
import pytest

from app.llm.base import LLMOutputError, LLMResponse
from app.quiz.generator import generate_quiz
from app.quiz.validator import validate_quiz_question
from app.retrieval.vector import RetrievedChunk


def _sample_chunk(chunk_id: int = 11) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        commit_sha="e" * 40,
        file_path="billing.py",
        language="python",
        symbol_name="compute_tax",
        symbol_kind="function",
        start_line=15,
        end_line=19,
        content=(
            "def compute_tax(amount: float, tax_rate: float = 0.18) -> float:\n"
            "    if amount < 0 or tax_rate < 0:\n"
            "        raise ValueError('negative')\n"
            "    return round(amount * tax_rate, 2)\n"
        ),
        similarity=0.9,
    )


def test_validate_quiz_question_accepts_grounded_mcq():
    chunk = _sample_chunk(11)
    raw = {
        "question_text": "What is the default tax_rate in compute_tax?",
        "options": {"A": "0.05", "B": "0.18", "C": "0.25", "D": "0.10"},
        "correct_option": "B",
        "explanation": "The signature sets tax_rate: float = 0.18.",
        "cited_chunk_id": 11,
        "evidence_quote": "tax_rate: float = 0.18",
    }
    validated = validate_quiz_question(raw, [chunk])
    assert validated.validation_status == "accepted"
    assert validated.rejection_reason is None
    assert validated.citation is not None
    assert validated.citation.chunk_id == 11
    assert validated.citation.commit_sha == "e" * 40


def test_validate_quiz_question_rejects_bad_chunk_id_quote_and_options():
    chunk = _sample_chunk(11)

    # Hallucinated chunk ID
    bad_chunk = validate_quiz_question(
        {
            "question_text": "Q?",
            "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
            "correct_option": "A",
            "explanation": "Because",
            "cited_chunk_id": 999,
            "evidence_quote": "tax_rate: float = 0.18",
        },
        [chunk],
    )
    assert bad_chunk.validation_status == "rejected"
    assert "999" in (bad_chunk.rejection_reason or "")

    # Fabricated quote not inside cited chunk
    bad_quote = validate_quiz_question(
        {
            "question_text": "Q?",
            "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
            "correct_option": "A",
            "explanation": "Because",
            "cited_chunk_id": 11,
            "evidence_quote": "return amount * 0.99",
        },
        [chunk],
    )
    assert bad_quote.validation_status == "rejected"
    assert "verbatim" in (bad_quote.rejection_reason or "")

    # Duplicate options
    dup_opts = validate_quiz_question(
        {
            "question_text": "Q?",
            "options": {"A": "0.18", "B": "0.18", "C": "0.25", "D": "0.10"},
            "correct_option": "A",
            "explanation": "Because",
            "cited_chunk_id": 11,
            "evidence_quote": "tax_rate: float = 0.18",
        },
        [chunk],
    )
    assert dup_opts.validation_status == "rejected"
    assert "distinct" in (dup_opts.rejection_reason or "")

    # Invalid correct_option
    bad_key = validate_quiz_question(
        {
            "question_text": "Q?",
            "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
            "correct_option": "E",
            "explanation": "Because",
            "cited_chunk_id": 11,
            "evidence_quote": "tax_rate: float = 0.18",
        },
        [chunk],
    )
    assert bad_key.validation_status == "rejected"


def test_generate_quiz_keeps_accepted_rejects_unsupported_and_raises_on_bad_json():
    chunk = _sample_chunk(11)
    payload = {
        "questions": [
            {
                "question_text": "What does compute_tax raise for negative amount?",
                "options": {"A": "ValueError", "B": "KeyError", "C": "TypeError", "D": "None"},
                "correct_option": "A",
                "explanation": "It explicitly raises ValueError.",
                "cited_chunk_id": 11,
                "evidence_quote": "raise ValueError('negative')",
            },
            {
                "question_text": "Unsupported hallucinated question",
                "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
                "correct_option": "C",
                "explanation": "Made up",
                "cited_chunk_id": 11,
                "evidence_quote": "this line does not exist in code",
            },
        ]
    }

    class _QuizLLM:
        def __init__(self, reply: str, checker_reply: str = '{"supported_options": ["A"], "reason": "Matches ValueError."}'):
            self.reply = reply
            self.checker_reply = checker_reply
            self.call_count = 0

        def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
            assert json_mode is True
            assert "<untrusted_code_chunk" in user_prompt
            self.call_count += 1
            text = self.reply if self.call_count == 1 else self.checker_reply
            return LLMResponse(text=text, model="fake-groq", prompt_tokens=90, completion_tokens=60)

    quiz = generate_quiz(
        topic="tax calculation",
        count=2,
        chunks=[chunk],
        llm=_QuizLLM(json.dumps(payload)),
        repo_id=uuid4(),
        commit_sha="e" * 40,
    )
    assert quiz.accepted_count == 1
    assert quiz.rejected_count == 1
    assert len(quiz.questions) == 2

    with pytest.raises(LLMOutputError, match="invalid JSON"):
        generate_quiz(
            topic="tax",
            count=1,
            chunks=[chunk],
            llm=_QuizLLM("not json"),
            repo_id=uuid4(),
            commit_sha="e" * 40,
        )


def test_blind_checker_rejects_database_question_on_add_function_and_hides_marked_answer():
    from app.llm.base import LLMError
    from app.quiz.validator import verify_quiz_answer_support

    add_chunk = RetrievedChunk(
        chunk_id=55,
        commit_sha="e" * 40,
        file_path="math_utils.py",
        language="python",
        symbol_name="add",
        symbol_kind="function",
        start_line=1,
        end_line=2,
        content="def add(a: int, b: int) -> int:\n    return a + b\n",
        similarity=0.8,
    )
    candidate = validate_quiz_question(
        {
            "question_text": "Which database does this code use?",
            "options": {"A": "PostgreSQL", "B": "MongoDB", "C": "MySQL", "D": "SQLite"},
            "correct_option": "A",
            "explanation": "It uses PostgreSQL.",
            "cited_chunk_id": 55,
            "evidence_quote": "return",
        },
        [add_chunk],
    )
    # Step 1 passes because "return" is literally in add() (6 chars).
    assert candidate.validation_status == "accepted"

    seen_prompts: list[str] = []

    class _CheckerLLM:
        def __init__(self, reply: str | Exception):
            self.reply = reply

        def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
            seen_prompts.append(system_prompt + "\n" + user_prompt)
            assert json_mode is True
            if isinstance(self.reply, Exception):
                raise self.reply
            return LLMResponse(text=self.reply, model="fake-checker")

    # 1. Checker says none supported -> rejected.
    rejected_none = verify_quiz_answer_support(
        candidate,
        add_chunk,
        _CheckerLLM('{"supported_options": [], "reason": "add() mentions no database."}'),
    )
    assert rejected_none.validation_status == "rejected"
    assert "no option" in (rejected_none.rejection_reason or "").lower() or "none" in (rejected_none.rejection_reason or "").lower()
    # Prompt MUST be blind: must NOT leak which option was marked correct or the explanation.
    assert "correct_option" not in seen_prompts[0].lower()
    assert "It uses PostgreSQL." not in seen_prompts[0]
    assert "marked correct" not in seen_prompts[0].lower()

    # 2. Checker says multiple options supported -> rejected.
    rejected_multi = verify_quiz_answer_support(
        candidate,
        add_chunk,
        _CheckerLLM('{"supported_options": ["A", "C"], "reason": "ambiguous"}'),
    )
    assert rejected_multi.validation_status == "rejected"

    # 3. Checker says a different option -> rejected.
    rejected_wrong = verify_quiz_answer_support(
        candidate,
        add_chunk,
        _CheckerLLM('{"supported_options": ["B"], "reason": "disagrees"}'),
    )
    assert rejected_wrong.validation_status == "rejected"

    # 4. Checker raises LLMError -> rejected.
    rejected_err = verify_quiz_answer_support(candidate, add_chunk, _CheckerLLM(LLMError("rate limited")))
    assert rejected_err.validation_status == "rejected"

    # 5. Checker returns invalid JSON -> rejected.
    rejected_bad_json = verify_quiz_answer_support(candidate, add_chunk, _CheckerLLM("not json"))
    assert rejected_bad_json.validation_status == "rejected"

    # 6. Checker returns exact matching single option -> accepted.
    accepted = verify_quiz_answer_support(
        candidate,
        add_chunk,
        _CheckerLLM('{"supported_options": ["A"], "reason": "exactly A"}'),
    )
    assert accepted.validation_status == "accepted"
