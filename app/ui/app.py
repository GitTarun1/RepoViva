"""Streamlit UI for RepoViva: Ask, Security Scan, and Quiz."""

import os
import httpx
import streamlit as st

if __package__:
    from app.ui.state import (
        clear_index_message,
        pop_or_read_index_message,
        record_index_message,
    )
else:
    # When launched via `streamlit run app/ui/app.py`, `__package__` is empty and
    # Python puts `app/ui/` on sys.path[0], so import sibling `state.py` directly
    # without letting `app.py` shadow the top-level `app/` package.
    from state import (
        clear_index_message,
        pop_or_read_index_message,
        record_index_message,
    )

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _api_get(path: str):
    response = httpx.get(f"{API_BASE_URL}{path}", timeout=30.0)
    if response.status_code >= 400:
        detail = (
            response.json().get("detail", response.text)
            if response.headers.get("content-type", "").startswith("application/json")
            else response.text
        )
        raise RuntimeError(detail)
    return response.json()


def _api_post(path: str, payload: dict | None = None, timeout: float = 300.0):
    response = httpx.post(f"{API_BASE_URL}{path}", json=payload or {}, timeout=timeout)
    if response.status_code >= 400:
        detail = (
            response.json().get("detail", response.text)
            if response.headers.get("content-type", "").startswith("application/json")
            else response.text
        )
        raise RuntimeError(detail)
    return response.json()


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_repos() -> list[dict]:
    return _api_get("/repos")


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_scans(repo_id: str) -> dict:
    return _api_get(f"/repos/{repo_id}/scans")


@st.cache_data(ttl=60, show_spinner=False)
def _fetch_quizzes(repo_id: str) -> list[dict]:
    return _api_get(f"/repos/{repo_id}/quizzes")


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


st.set_page_config(page_title="RepoViva", layout="wide")
st.title("RepoViva")

with st.sidebar:
    st.header("Repository")
    saved_message = pop_or_read_index_message(st.session_state)
    if saved_message:
        st.success(saved_message)

    repo_url = st.text_input(
        "GitHub URL",
        placeholder="https://github.com/owner/repo",
    )
    if st.button("Index repo", type="primary"):
        if not repo_url.strip():
            st.warning("Enter a public https://github.com/owner/repo URL.")
        else:
            clear_index_message(st.session_state)
            with st.spinner("Indexing repository..."):
                try:
                    result = _api_post("/repos", {"url": repo_url.strip()})
                    msg = (
                        f"{result['owner']}/{result['name']} is already indexed."
                        if result.get("already_indexed")
                        else f"Indexed {result['owner']}/{result['name']}."
                    )
                    _fetch_repos.clear()
                    record_index_message(st.session_state, msg)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

repos: list[dict] = []
repos_error: str | None = None
try:
    repos = _fetch_repos()
except Exception as exc:  # noqa: BLE001
    repos_error = str(exc)

if repos_error:
    st.error(f"Could not connect to RepoViva backend: {repos_error}")
    st.info("Start the backend with: `uvicorn app.api.main:app --reload`")
    selected_repo = None
else:
    ready_repos = [r for r in repos if r["status"] == "ready"]
    if not ready_repos:
        st.info("Paste a public GitHub URL in the sidebar and click **Index repo** to begin.")
        selected_repo = None
    else:
        repo_labels = {f"{r['owner']}/{r['name']}": r for r in ready_repos}
        selected_label = st.selectbox("Choose a repository", list(repo_labels.keys()))
        selected_repo = repo_labels[selected_label]

tab_ask, tab_scan, tab_quiz = st.tabs(["Ask", "Security Scan", "Quiz"])

with tab_ask:
    st.subheader("Ask a question")
    if selected_repo is None:
        st.info("Index and select a repository first.")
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
    if selected_repo is None:
        st.info("Index and select a repository first.")
    else:
        repo_id = selected_repo["id"]
        if st.button("Run security scan"):
            with st.spinner("Scanning repository..."):
                try:
                    _api_post(f"/repos/{repo_id}/scan", timeout=300.0)
                    _fetch_scans.clear()
                    st.success("Security scan finished.")
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

        try:
            scan_data = _fetch_scans(repo_id)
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
                                        _api_post(f"/findings/{f['id']}/explain", timeout=60.0)
                                        _fetch_scans.clear()
                                        st.rerun()
                                    except Exception as exc:  # noqa: BLE001
                                        st.error(str(exc))

with tab_quiz:
    st.subheader("Quiz")
    if selected_repo is None:
        st.info("Index and select a repository first.")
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
                        )
                        _fetch_quizzes.clear()
                        st.success("Quiz ready.")
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))

        try:
            saved_quizzes = _fetch_quizzes(repo_id)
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
                        for key in ("A", "B", "C", "D"):
                            if key in q.get("options", {}):
                                st.write(f"- **{key}:** {q['options'][key]}")
                        st.success(f"Answer: **{q['correct_option']}** — {q['explanation']}")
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
