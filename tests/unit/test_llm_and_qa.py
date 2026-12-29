"""Unit tests for GroqClient masking/config and grounded Q&A citation verification."""

import json
import httpx
import pytest

from app.config import Settings
from app.llm.base import LLMConfigError, LLMError, LLMOutputError, LLMResponse
from app.llm.groq import GroqClient
from app.llm.qa import ABSTENTION_ANSWER, answer_question
from app.retrieval.vector import RetrievedChunk


class FakeLLM:
    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.calls: list[tuple[str, str, bool]] = []

    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt, json_mode))
        return LLMResponse(
            text=self.reply_text,
            model="fake-model",
            prompt_tokens=100,
            completion_tokens=20,
        )


def _sample_chunk(chunk_id: int = 7, content: str = "def ping(): return 'pong'") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        commit_sha="a" * 40,
        file_path="app/ping.py",
        language="python",
        symbol_name="ping",
        symbol_kind="function",
        start_line=1,
        end_line=1,
        content=content,
        similarity=0.82,
    )


def test_groq_client_requires_api_key():
    client = GroqClient(Settings(GROQ_API_KEY=""))
    with pytest.raises(LLMConfigError):
        client.generate("sys", "user")


def test_groq_client_uses_env_model_and_masks_outbound_secrets():
    captured_body = {}
    fake_secret = "gsk_" + "Z9y8X7w6V5u4T3s2R1q0P9o8"

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        assert request.url.path == "/openai/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-120b",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3},
            },
        )

    settings = Settings(GROQ_API_KEY="gsk_testkey12345678901234", GROQ_MODEL="openai/gpt-oss-120b")
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        groq = GroqClient(settings, http_client=http_client)
        resp = groq.generate("system", f"Here is a leak: {fake_secret}")

    assert captured_body["model"] == "openai/gpt-oss-120b"
    assert captured_body["max_completion_tokens"] == 3000
    assert fake_secret not in json.dumps(captured_body)
    assert "[REDACTED]" in json.dumps(captured_body)
    assert resp.prompt_tokens == 11
    assert resp.completion_tokens == 3
    assert resp.total_tokens == 14


def test_groq_client_does_not_leak_api_key_on_error():
    api_key = "gsk_" + "secretkeyvalue1234567890"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"Invalid key {api_key}")

    settings = Settings(GROQ_API_KEY=api_key, GROQ_MODEL="openai/gpt-oss-20b")
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        groq = GroqClient(settings, http_client=http_client)
        with pytest.raises(LLMError) as exc_info:
            groq.generate("sys", "user")
    assert api_key not in str(exc_info.value)


def test_groq_client_retries_429_using_retry_after_and_stops_on_very_long_wait():
    from app.llm.base import LLMRateLimitError

    attempts = {"count": 0}
    sleeps: list[float] = []

    def handler_retry_then_ok(_request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"retry-after": "2"}, text="rate limit")
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    settings = Settings(
        GROQ_API_KEY="gsk_testkey12345678901234",
        GROQ_MODEL="openai/gpt-oss-20b",
        GROQ_MAX_RETRIES=3,
        GROQ_MAX_RETRY_WAIT_SECONDS=30,
    )
    with httpx.Client(transport=httpx.MockTransport(handler_retry_then_ok)) as http_client:
        groq = GroqClient(settings, http_client=http_client, sleep_fn=sleeps.append)
        resp = groq.generate("sys", "user")
    assert resp.text == "ok"
    assert attempts["count"] == 2
    assert sleeps == [2.0]

    # Very long Retry-After (e.g. daily quota exhausted) must raise immediately without sleeping!
    long_sleeps: list[float] = []

    def handler_long_wait(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "3600"}, text="daily limit")

    with httpx.Client(transport=httpx.MockTransport(handler_long_wait)) as http_client:
        groq = GroqClient(settings, http_client=http_client, sleep_fn=long_sleeps.append)
        with pytest.raises(LLMRateLimitError) as exc_info:
            groq.generate("sys", "user")
    assert exc_info.value.retry_after_seconds == 3600.0
    assert long_sleeps == []


def test_answer_question_abstains_without_llm_call_when_no_chunks():
    llm = FakeLLM('{"abstained": false, "answer": "nope", "cited_chunk_ids": [1]}')
    result = answer_question("Where is billing?", [], llm)
    assert result.abstained is True
    assert result.answer == ABSTENTION_ANSWER
    assert result.citations == []
    assert llm.calls == []


def test_answer_question_returns_verified_citation_and_delimiters():
    chunk = _sample_chunk(chunk_id=42)
    llm = FakeLLM(
        '```json\n{"abstained": false, "answer": "It returns pong.", "cited_chunk_ids": [42, 999]}\n```'
    )
    result = answer_question("What does ping return?", [chunk], llm)

    assert result.abstained is False
    assert result.answer == "It returns pong."
    assert len(result.citations) == 1
    assert result.citations[0].chunk_id == 42
    assert result.citations[0].commit_sha == "a" * 40
    # Verify untrusted data delimiter, json_mode request, and no-chunk-mention rule.
    system_prompt, user_prompt, json_mode = llm.calls[0]
    assert '<untrusted_code_chunk id="42"' in user_prompt
    assert "never mention" in system_prompt.lower()
    assert "chunk" in system_prompt.lower()
    assert json_mode is True


def test_answer_question_forces_abstention_when_citations_are_fabricated():
    chunk = _sample_chunk(chunk_id=7)
    llm = FakeLLM('{"abstained": false, "answer": "Made up.", "cited_chunk_ids": [999]}')
    result = answer_question("Explain auth", [chunk], llm)

    assert result.abstained is True
    assert result.answer == ABSTENTION_ANSWER
    assert result.citations == []


def test_groq_client_sends_json_object_response_format_when_json_mode():
    captured_body = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [{"message": {"content": '{"abstained": true, "answer": "I don\'t know.", "cited_chunk_ids": []}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5},
            },
        )

    settings = Settings(GROQ_API_KEY="gsk_testkey12345678901234", GROQ_MODEL="openai/gpt-oss-20b")
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        groq = GroqClient(settings, http_client=http_client)
        groq.generate("Return valid JSON.", "question", json_mode=True)

    assert captured_body["response_format"] == {"type": "json_object"}


def test_answer_question_raises_and_logs_on_malformed_json(caplog):
    chunk = _sample_chunk(chunk_id=7)
    llm = FakeLLM("Sure! The answer is definitely foo.")

    with caplog.at_level("WARNING"):
        with pytest.raises(LLMOutputError, match="invalid JSON"):
            answer_question("Explain foo", [chunk], llm)

    assert any("invalid JSON" in rec.message or "malformed" in rec.message.lower() for rec in caplog.records)


def test_answer_question_raises_and_logs_on_empty_output(caplog):
    chunk = _sample_chunk(chunk_id=7)
    llm = FakeLLM("   \n  ")

    with caplog.at_level("WARNING"):
        with pytest.raises(LLMOutputError, match="empty"):
            answer_question("Explain foo", [chunk], llm)

    assert any("empty" in rec.message.lower() for rec in caplog.records)


def test_answer_question_includes_trimmed_overview_and_citable_file_tree():
    readme_chunk = RetrievedChunk(
        chunk_id=10,
        commit_sha="a" * 40,
        file_path="README.md",
        language="markdown",
        symbol_name="README.md",
        symbol_kind="document",
        start_line=1,
        end_line=2,
        content="# Demo\nA small API service.\n" + ("x" * 15000),
        similarity=0.0,
    )
    req_chunk = RetrievedChunk(
        chunk_id=11,
        commit_sha="a" * 40,
        file_path="requirements.txt",
        language="config",
        symbol_name="requirements.txt",
        symbol_kind="document",
        start_line=1,
        end_line=1,
        content="fastapi==0.168.4",
        similarity=0.0,
    )
    llm = FakeLLM(
        '{"abstained": false, "answer": "It is structured with app/main.py.", "cited_chunk_ids": [-1, 10]}'
    )
    res = answer_question(
        question="How is it structured?",
        chunks=[],
        llm=llm,
        overview_chunks=[readme_chunk, req_chunk],
        file_tree="README.md\napp/main.py\n" + ("dir/file.py\n" * 400),
        commit_sha="a" * 40,
    )
    assert res.abstained is False
    assert {c.file_path for c in res.citations} == {"PROJECT_TREE", "README.md"}

    _, user_prompt, _ = llm.calls[0]
    assert 'file="PROJECT_TREE"' in user_prompt
    assert 'file="README.md"' in user_prompt
    assert "... [truncated]" in user_prompt
    # Trimmed README fills budget before req_chunk, keeping prompt bounded.
    assert len(user_prompt) < 16500


def test_answer_question_caps_prompt_plus_reply_under_8000_tokens_and_trims_overview_first():
    from app.llm.groq import MAX_COMPLETION_TOKENS
    from app.llm.qa import MAX_TOTAL_TOKENS, estimate_tokens

    big_overview = [
        RetrievedChunk(
            chunk_id=10,
            commit_sha="a" * 40,
            file_path="README.md",
            language="markdown",
            symbol_name="README.md",
            symbol_kind="document",
            start_line=1,
            end_line=200,
            content="Overview text " * 900,
            similarity=0.0,
        ),
        RetrievedChunk(
            chunk_id=11,
            commit_sha="a" * 40,
            file_path="requirements.txt",
            language="config",
            symbol_name="requirements.txt",
            symbol_kind="document",
            start_line=1,
            end_line=50,
            content="pkg==1.0.0\n" * 600,
            similarity=0.0,
        ),
    ]
    code_chunks = [
        RetrievedChunk(
            chunk_id=100 + i,
            commit_sha="a" * 40,
            file_path=f"src/mod_{i}.py",
            language="python",
            symbol_name=f"fn_{i}",
            symbol_kind="function",
            start_line=1,
            end_line=80,
            content=f"def fn_{i}():\n    return '{'x' * 3500}'\n",
            similarity=0.9 - i * 0.05,
        )
        for i in range(4)
    ]

    llm = FakeLLM('{"abstained": false, "answer": "Handled.", "cited_chunk_ids": [100]}')
    answer_question(
        question="How does mod_0 work?",
        chunks=code_chunks,
        llm=llm,
        overview_chunks=big_overview,
        file_tree="README.md\n" + ("app/file.py\n" * 300),
        commit_sha="a" * 40,
    )
    sys_prompt, usr_prompt, _ = llm.calls[0]
    total_est = estimate_tokens(sys_prompt) + estimate_tokens(usr_prompt) + MAX_COMPLETION_TOKENS
    assert total_est <= MAX_TOTAL_TOKENS
    # Overview was trimmed/dropped first so top-ranked code chunk mod_0 stays intact!
    assert 'file="src/mod_0.py"' in usr_prompt
    assert 'file="requirements.txt"' not in usr_prompt
