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


def test_fresh_session_hides_previously_indexed_repos_and_uses_only_session_repo(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import httpx

    ui_path = Path(__file__).resolve().parent.parent.parent / "app" / "ui" / "app.py"
    called_urls: list[str] = []

    def _fake_get(url, **_kwargs):
        called_urls.append(url)
        if url.endswith("/repos"):
            raise AssertionError("UI must not call GET /repos or list previously indexed repos.")
        if url.endswith("/scans"):
            return httpx.Response(200, json={"scans": [], "findings": []})
        if url.endswith("/quizzes"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    def _fake_post(url, **_kwargs):
        called_urls.append(url)
        if url.endswith("/repos"):
            return httpx.Response(
                200,
                json={"id": "33333333-3333-3333-3333-333333333333", "owner": "octocat", "name": "hello"},
            )
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(httpx, "post", _fake_post)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    import streamlit as st
    st.cache_data.clear()

    # Fresh session (e.g. another device) has no repo selector and never calls GET /repos.
    at = AppTest.from_file(ui_path).run()
    assert not at.exception
    assert len(at.selectbox) == 0
    assert not any(u.endswith("/repos") for u in called_urls)

    # After indexing in this session, the session's repo becomes active without any dropdown.
    at.sidebar.text_input[0].set_value("https://github.com/octocat/hello")
    next(b for b in at.sidebar.button if b.label == "Index repo").click().run()
    assert not at.exception
    assert len(at.selectbox) == 0
    assert any("octocat/hello" in c.value for c in at.caption)
    assert any("Indexed octocat/hello." in s.value for s in at.sidebar.success)


def test_quiz_hides_answers_until_selection_and_password_gate_blocks_app(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import httpx

    ui_path = Path(__file__).resolve().parent.parent.parent / "app" / "ui" / "app.py"

    def _fake_get(url, **_kwargs):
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

    at = AppTest.from_file(ui_path)
    at.session_state["active_repo"] = {
        "id": "11111111-1111-1111-1111-111111111111",
        "owner": "acme",
        "name": "demo",
    }
    at.run()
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
    both_missing = AppTest.from_file(ui_path)
    both_missing.session_state["active_repo"] = {
        "id": "22222222-2222-2222-2222-222222222222",
        "owner": "acme",
        "name": "scan-demo",
    }
    both_missing.run()
    assert not both_missing.exception
    assert any(
        "free hosting limits" in info.value and "docker compose up --build" in info.value
        for info in both_missing.info
    )
    scan_btn = next(b for b in both_missing.button if b.label == "Run security scan")
    assert scan_btn.disabled is True

    # Only one missing -> keep normal behavior (button enabled, per-scanner warning shown).
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/gitleaks" if cmd == "custom-gitleaks" else None)
    one_missing = AppTest.from_file(ui_path)
    one_missing.session_state["active_repo"] = {
        "id": "22222222-2222-2222-2222-222222222222",
        "owner": "acme",
        "name": "scan-demo",
    }
    one_missing.run()
    assert not one_missing.exception
    assert not any("free hosting limits" in info.value for info in one_missing.info)
    scan_btn_one = next(b for b in one_missing.button if b.label == "Run security scan")
    assert scan_btn_one.disabled is False
    assert any("Semgrep is not installed" in w.value for w in one_missing.warning)


def test_user_notes_example_repo_button_and_429_message(monkeypatch):
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import httpx

    ui_path = Path(__file__).resolve().parent.parent.parent / "app" / "ui" / "app.py"
    posted: list[tuple[str, dict]] = []

    def _fake_get(url, **_kwargs):
        if url.endswith("/scans"):
            return httpx.Response(200, json={"scans": [], "findings": []})
        if url.endswith("/quizzes"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    def _fake_post(url, json=None, **_kwargs):
        posted.append((url, json or {}))
        if url.endswith("/repos"):
            return httpx.Response(
                200,
                json={"id": "44444444-4444-4444-4444-444444444444", "owner": "GitTarun1", "name": "RepoViva"},
            )
        if url.endswith("/ask"):
            return httpx.Response(429, json={"detail": "raw groq quota json"})
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "get", _fake_get)
    monkeypatch.setattr(httpx, "post", _fake_post)
    monkeypatch.delenv("APP_PASSWORD", raising=False)
    import streamlit as st
    st.cache_data.clear()

    at = AppTest.from_file(ui_path).run()
    assert not at.exception
    assert any("Please don't refresh the page. Public Python and Java repos only." in c.value for c in at.sidebar.caption)
    assert any("AI answers can be wrong. Check the source lines." in c.value for c in at.caption)

    # Clicking "Try an example repo" indexes https://github.com/GitTarun1/RepoViva.
    next(b for b in at.sidebar.button if b.label == "Try an example repo").click().run()
    assert not at.exception
    assert any(p[1].get("url") == "https://github.com/GitTarun1/RepoViva" for p in posted)
    assert any("GitTarun1/RepoViva" in c.value for c in at.caption)

    # Hitting HTTP 429 shows friendly free-limit message instead of raw error.
    at.text_area[0].set_value("What does this do?")
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception
    assert any("Free limit reached. Please try again later." in e.value for e in at.error)
    assert not any("raw groq quota json" in e.value for e in at.error)
