"""Unit tests for Streamlit session-state persistence of indexing feedback messages."""

from app.ui.state import pop_or_read_index_message, record_index_message


def test_index_success_message_persists_across_rerun():
    state: dict = {}
    record_index_message(state, "Indexed 3 files into 12 chunks in 450 ms.")

    # Simulate Streamlit rerun reading the message from session_state.
    assert pop_or_read_index_message(state) == "Indexed 3 files into 12 chunks in 450 ms."
    # Still visible on subsequent reruns until overwritten/cleared.
    assert pop_or_read_index_message(state) == "Indexed 3 files into 12 chunks in 450 ms."


def test_index_message_replaces_previous_message():
    state: dict = {}
    record_index_message(state, "Old message")
    record_index_message(state, "New message")
    assert pop_or_read_index_message(state) == "New message"


def test_is_password_valid_handles_disabled_and_constant_time_check():
    from app.ui.state import is_password_valid

    assert is_password_valid("", "") is True
    assert is_password_valid("anything", "") is True
    assert is_password_valid("secret123", "secret123") is True
    assert is_password_valid("wrong", "secret123") is False


def test_quiz_hides_answers_until_selection_and_password_gate_blocks_app(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import httpx

    ui_path = Path(__file__).resolve().parent.parent.parent / "app" / "ui" / "app.py"

    def _fake_get(url, **_kwargs):
        if url.endswith("/repos"):
            return httpx.Response(
                200,
                json=[{"id": "11111111-1111-1111-1111-111111111111", "owner": "acme", "name": "demo", "status": "ready"}],
            )
        if url.endswith("/scans"):
            return httpx.Response(200, json={"scans": [], "findings": []})
        if url.endswith("/quizzes"):
            return httpx.Response(
                200,
                json=[
                    {
                        "quiz_id": "q1",
                        "topic": "basics",
                        "questions": [
                            {
                                "id": 1,
                                "question_text": "What does add return?",
                                "options": {"A": "a + b", "B": "a - b", "C": "0", "D": "None"},
                                "correct_option": "A",
                                "explanation": "It sums a and b.",
                                "citation": {"file_path": "math.py", "start_line": 1, "end_line": 2},
                                "validation_status": "accepted",
                            }
                        ],
                    }
                ],
            )
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    import streamlit as st
    st.cache_data.clear()

    at = AppTest.from_file(ui_path).run()
    assert not at.exception
    # Answer and explanation must be hidden before user chooses an option.
    all_success = [s.value for s in at.success]
    assert not any("It sums a and b." in s for s in all_success)
    assert len(at.radio) == 1
    assert at.radio[0].value is None

    # After selecting the right option, answer + explanation appear.
    at.radio[0].set_value("A").run()
    assert any("Correct!" in s.value and "It sums a and b." in s.value for s in at.success)

    # Password gate blocks UI when APP_PASSWORD is set.
    monkeypatch.setenv("APP_PASSWORD", "topsecret")
    locked = AppTest.from_file(ui_path).run()
    assert not locked.exception
    assert len(locked.radio) == 0
    assert any("Sign in to RepoViva" in s.value for s in locked.subheader)


def test_security_scan_notice_when_both_scanners_missing_vs_one_missing(monkeypatch):
    from pathlib import Path
    import shutil
    from streamlit.testing.v1 import AppTest
    import httpx

    ui_path = Path(__file__).resolve().parent.parent.parent / "app" / "ui" / "app.py"

    def _fake_get(url, **_kwargs):
        if url.endswith("/repos"):
            return httpx.Response(
                200,
                json=[{"id": "22222222-2222-2222-2222-222222222222", "owner": "acme", "name": "scan-demo", "status": "ready"}],
            )
        if url.endswith("/scans"):
            return httpx.Response(
                200,
                json={
                    "scans": [
                        {"scanner": "semgrep", "status": "unavailable"},
                        {"scanner": "gitleaks", "status": "completed"},
                    ],
                    "findings": [],
                },
            )
        if url.endswith("/quizzes"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    monkeypatch.setenv("SEMGREP_BIN", "custom-semgrep")
    monkeypatch.setenv("GITLEAKS_BIN", "custom-gitleaks")
    import streamlit as st
    st.cache_data.clear()

    # Both missing -> info box with Docker steps, Run security scan button disabled.
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    both_missing = AppTest.from_file(ui_path).run()
    assert not both_missing.exception
    assert any(
        "free hosting limits" in info.value and "docker compose up --build" in info.value
        for info in both_missing.info
    )
    scan_btn = next(b for b in both_missing.button if b.label == "Run security scan")
    assert scan_btn.disabled is True

    # Only one missing -> keep normal behavior (button enabled, per-scanner warning shown).
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/gitleaks" if cmd == "custom-gitleaks" else None)
    one_missing = AppTest.from_file(ui_path).run()
    assert not one_missing.exception
    assert not any("free hosting limits" in info.value for info in one_missing.info)
    scan_btn_one = next(b for b in one_missing.button if b.label == "Run security scan")
    assert scan_btn_one.disabled is False
    assert any("Semgrep is not installed" in w.value for w in one_missing.warning)
