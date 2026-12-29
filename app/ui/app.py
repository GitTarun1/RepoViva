"""Streamlit UI for RepoViva: Ask, Security Scan, and Quiz."""

import os
import shutil
from uuid import uuid4

import httpx
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

if __package__:
    from app.ui.state import (
        clear_index_message,
        is_password_valid,
        pop_or_read_index_message,
        record_index_message,
    )
else:
    # When launched via `streamlit run app/ui/app.py`, `__package__` is empty and
    # Python puts `app/ui/` on sys.path[0], so import sibling `state.py` directly
    # without letting `app.py` shadow the top-level `app/` package.
    from state import (
        clear_index_message,
        is_password_valid,
        pop_or_read_index_message,
        record_index_message,
    )

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
EXAMPLE_REPO_URL = "https://github.com/GitTarun1/RepoViva"
FREE_LIMIT_MESSAGE = "Free limit reached. Please try again later."


def _get_session_id() -> str:
    if "repoviva_session_id" not in st.session_state:
        st.session_state["repoviva_session_id"] = str(uuid4())
    return str(st.session_state["repoviva_session_id"])


def _get_app_password() -> str:
    env_pw = os.getenv("APP_PASSWORD", "").strip()
    if env_pw:
        return env_pw
    try:
        secret_pw = st.secrets.get("APP_PASSWORD", "")
        return str(secret_pw).strip() if secret_pw is not None else ""
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        return ""


def _require_app_password() -> None:
    expected = _get_app_password()
    if not expected or st.session_state.get("repoviva_authenticated"):
        return

    st.subheader("Sign in to RepoViva")
    with st.form("app_password_form"):
        entered = st.text_input("App password", type="password")
        submitted = st.form_submit_button("Unlock", type="primary")
    if submitted:
        if is_password_valid(entered, expected):
            st.session_state["repoviva_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")
    st.stop()


def _raise_for_api_error(response: httpx.Response) -> None:
    if response.status_code < 400:
        return
    if response.status_code == 429:
        raise RuntimeError(FREE_LIMIT_MESSAGE)
    detail = (
        response.json().get("detail", response.text)
        if response.headers.get("content-type", "").startswith("application/json")
        else response.text
    )
    if isinstance(detail, str) and ("rate limit" in detail.lower() or "http 429" in detail.lower()):
        raise RuntimeError(FREE_LIMIT_MESSAGE)
    raise RuntimeError(detail)


def _api_get(path: str, session_id: str | None = None):
    headers = {"X-Session-ID": session_id} if session_id else {}
    response = httpx.get(f"{API_BASE_URL}{path}", headers=headers, timeout=30.0)
    _raise_for_api_error(response)
    return response.json()


def _api_post(
    path: str,
    payload: dict | None = None,
    timeout: float = 300.0,
    session_id: str | None = None,
):
    headers = {"X-Session-ID": session_id} if session_id else {}
    response = httpx.post(
        f"{API_BASE_URL}{path}",
        json=payload or {},
        headers=headers,
        timeout=timeout,
    )
    _raise_for_api_error(response)
    return response.json()


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_scans(repo_id: str, _session_id: str = "") -> dict:
    return _api_get(f"/repos/{repo_id}/scans", session_id=_session_id or None)


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_quizzes(repo_id: str, _session_id: str = "") -> list[dict]:
    return _api_get(f"/repos/{repo_id}/quizzes", session_id=_session_id or None)


def _missing_scanner_message(scanner: str) -> str:
    if scanner == "semgrep":
        return "Semgrep is not installed. Install Semgrep to check code for security bugs."
    if scanner == "gitleaks":
        return "Gitleaks is not installed. Install Gitleaks to check code for leaked secrets."
    return f"{scanner} is not installed."


def _format_source_line(file_path: str, start_line: int, end_line: int) -> str:
    if start_line == end_line:
        return f"Source: {file_path}, line {start_line}"
    return f"Source: {file_path}, lines {start_line}-{end_line}"


def _are_both_scanners_missing() -> bool:
    """Return True only when neither Semgrep nor Gitleaks is available on PATH."""
    semgrep_bin = os.getenv("SEMGREP_BIN", "semgrep").strip() or "semgrep"
    gitleaks_bin = os.getenv("GITLEAKS_BIN", "gitleaks").strip() or "gitleaks"
    return shutil.which(semgrep_bin) is None and shutil.which(gitleaks_bin) is None


st.set_page_config(page_title="RepoViva", layout="wide")
st.title("RepoViva")
_require_app_password()
session_id = _get_session_id()

def _run_index(raw_url: str, session_id: str) -> None:
    clear_index_message(st.session_state)
    with st.spinner("Indexing... this may take some time."):
        try:
            result = _api_post(
                "/repos",
                {"url": raw_url},
                session_id=session_id,
            )
            st.session_state["active_repo"] = {
                "id": result["id"],
                "owner": result["owner"],
                "name": result["name"],
            }
            msg = f"Indexed {result['owner']}/{result['name']}."
            _fetch_scans.clear()
            _fetch_quizzes.clear()
            record_index_message(st.session_state, msg)
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))


with st.sidebar:
    st.header("Repository")
    saved_message = pop_or_read_index_message(st.session_state)
    if saved_message:
        st.success(saved_message)

    repo_url = st.text_input(
        "GitHub URL",
        placeholder="https://github.com/owner/repo",
    )
    index_clicked = st.button("Index repo", type="primary")
    st.caption(
        "Indexing can take a few minutes, especially the first time. "
        "Please don't refresh the page. Public Python and Java repos only."
    )
    example_clicked = st.button("Try an example repo")

    if index_clicked:
        if not repo_url.strip():
            st.warning("Enter a public https://github.com/owner/repo URL.")
        else:
            _run_index(repo_url.strip(), session_id)
    elif example_clicked:
        _run_index(EXAMPLE_REPO_URL, session_id)

selected_repo = st.session_state.get("active_repo")
if selected_repo is None:
    st.info("Paste a public GitHub URL in the sidebar and click **Index repo** to begin.")
else:
    st.caption(f"Current repository: **{selected_repo['owner']}/{selected_repo['name']}**")

tab_ask, tab_scan, tab_quiz = st.tabs(["Ask", "Security Scan", "Quiz"])

with tab_ask:
    st.subheader("Ask a question")
    st.caption("AI answers can be wrong. Check the source lines.")
    if selected_repo is None:
        st.info("Index a repository in the sidebar first.")
    else:
        question = st.text_area(
            "Question",
            placeholder="How does authentication work in this project?",
            height=90,
        )
        if st.button("Ask"):
            if not question.strip():
                st.warning("Enter a question first.")
            else:
                with st.spinner("Thinking..."):
                    try:
                        ans = _api_post(
                            f"/repos/{selected_repo['id']}/ask",
                            {
                                "question": question.strip(),
                                "retrieval_mode": "hybrid",
                            },
                            timeout=90.0,
                            session_id=session_id,
                        )
                        if ans.get("abstained"):
                            st.warning(ans["answer"])
                        else:
                            st.write(ans["answer"])
                            for cite in ans.get("citations", []):
                                st.caption(
                                    _format_source_line(
                                        cite["file_path"],
                                        cite["start_line"],
                                        cite["end_line"],
                                    )
                                )
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

with tab_scan:
    st.subheader("Security Scan")
    both_scanners_missing = _are_both_scanners_missing()
    if both_scanners_missing:
        st.info(
            "Security scanning is off in this hosted demo because of free hosting limits. "
            "To use it, clone the repo and run it with Docker:\n\n"
            "```bash\n"
            "git clone https://github.com/GitTarun1/RepoViva.git\n"
            "cd RepoViva\n"
            "cp .env.example .env    # Windows: Copy-Item .env.example .env\n"
            "# add GROQ_API_KEY to .env\n"
            "docker compose up --build\n"
            "# open http://127.0.0.1:8501\n"
            "```"
        )
    if selected_repo is None:
        st.info("Index a repository in the sidebar first.")
    else:
        repo_id = selected_repo["id"]
        if st.button("Run security scan", disabled=both_scanners_missing):
            with st.spinner("Scanning repository..."):
                try:
                    _api_post(
                        f"/repos/{repo_id}/scan",
                        timeout=300.0,
                        session_id=session_id,
                    )
                    _fetch_scans.clear()
                    st.success("Security scan finished.")
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

        scan_data = None
        if not both_scanners_missing:
            try:
                scan_data = _fetch_scans(repo_id, _session_id=session_id)
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
                scan_data = None

        if scan_data is not None:
            latest_by_scanner: dict[str, dict] = {}
            for s in scan_data.get("scans", []):
                latest_by_scanner.setdefault(s["scanner"], s)

            for scanner_name, scan in latest_by_scanner.items():
                if scan["status"] == "unavailable":
                    st.warning(_missing_scanner_message(scanner_name))
                elif scan["status"] == "failed":
                    st.error(f"{scanner_name.capitalize()} scan failed: {scan.get('error_message') or 'Unknown error.'}")

            findings = scan_data.get("findings", [])
            if not findings:
                if latest_by_scanner and all(s["status"] == "completed" for s in latest_by_scanner.values()):
                    st.success("No security issues found.")
                elif not latest_by_scanner:
                    st.info("No scan run yet. Click **Run security scan** to check this repository.")
            else:
                for f in findings:
                    facts = f["facts"]
                    line_label = (
                        f"line {facts['start_line']}"
                        if facts["start_line"] == facts["end_line"]
                        else f"lines {facts['start_line']}-{facts['end_line']}"
                    )
                    with st.container(border=True):
                        st.markdown(
                            f"**{facts['severity']}** · `{facts['file_path']}`, {line_label}"
                        )
                        st.write(facts["raw_message"])

                        analysis = f.get("llm_analysis")
                        if analysis:
                            st.info(
                                f"**Explanation:** {analysis['explanation']}\n\n"
                                f"**Recommendation:** {analysis['recommendation']}"
                            )
                        else:
                            if st.button("Explain", key=f"explain_{f['id']}"):
                                with st.spinner("Explaining..."):
                                    try:
                                        _api_post(
                                            f"/findings/{f['id']}/explain",
                                            timeout=60.0,
                                            session_id=session_id,
                                        )
                                        _fetch_scans.clear()
                                        st.rerun()
                                    except Exception as exc:  # noqa: BLE001
                                        st.error(str(exc))

with tab_quiz:
    st.subheader("Quiz")
    st.caption("AI answers can be wrong. Check the source lines.")
    if selected_repo is None:
        st.info("Index a repository in the sidebar first.")
    else:
        repo_id = selected_repo["id"]
        quiz_topic = st.text_input("Topic", placeholder="authentication, billing, orders...")
        quiz_count = st.slider("Number of questions", min_value=1, max_value=5, value=3)
        if st.button("Generate quiz"):
            if not quiz_topic.strip():
                st.warning("Enter a quiz topic first.")
            else:
                with st.spinner("Generating quiz..."):
                    try:
                        _api_post(
                            f"/repos/{repo_id}/quizzes",
                            {"topic": quiz_topic.strip(), "count": quiz_count},
                            timeout=120.0,
                            session_id=session_id,
                        )
                        _fetch_quizzes.clear()
                        st.success("Quiz ready.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

        try:
            saved_quizzes = _fetch_quizzes(repo_id, _session_id=session_id)
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
            saved_quizzes = None

        if saved_quizzes is not None:
            shown_any = False
            for qz in saved_quizzes:
                accepted = [q for q in qz.get("questions", []) if q["validation_status"] == "accepted"]
                if not accepted:
                    continue
                shown_any = True
                st.markdown(f"#### {qz['topic']}")
                for idx, q in enumerate(accepted, start=1):
                    with st.container(border=True):
                        st.markdown(f"**Q{idx}. {q['question_text']}**")
                        options = q.get("options", {})
                        option_keys = [k for k in ("A", "B", "C", "D") if k in options]
                        choice = st.radio(
                            "Choose an option",
                            options=option_keys,
                            format_func=lambda k, opts=options: f"{k}: {opts[k]}",
                            index=None,
                            key=f"quiz_choice_{qz['quiz_id']}_{q.get('id', idx)}",
                            label_visibility="collapsed",
                        )
                        if choice is not None:
                            correct = q["correct_option"]
                            if choice == correct:
                                st.success(
                                    f"Correct! Answer: **{correct}** — {q['explanation']}"
                                )
                            else:
                                st.error(
                                    f"Not quite. You chose **{choice}**. "
                                    f"Correct answer: **{correct}** — {q['explanation']}"
                                )
                            if q.get("citation"):
                                cite = q["citation"]
                                st.caption(
                                    _format_source_line(
                                        cite["file_path"],
                                        cite["start_line"],
                                        cite["end_line"],
                                    )
                                )
            if not shown_any:
                st.info("No quiz questions yet. Enter a topic and click **Generate quiz**.")
