"""Streamlit UI for RepoViva: Ask (Phase 1), Evaluate (Phase 2), and Scan (Phase 3)."""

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
    response.raise_for_status()
    return response.json()


def _api_post(path: str, payload: dict | None = None, timeout: float = 300.0):
    response = httpx.post(f"{API_BASE_URL}{path}", json=payload or {}, timeout=timeout)
    if response.status_code >= 400:
        detail = (
            response.json().get("detail", response.text)
            if response.headers.get("content-type", "").startswith("application/json")
            else response.text
        )
        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
    return response.json()


st.set_page_config(page_title="RepoViva", layout="wide")
st.title("RepoViva")
st.caption("Ask cited questions, evaluate retrieval modes, and scan code with Semgrep & Gitleaks.")

with st.sidebar:
    st.header("1. Index Repository")
    saved_message = pop_or_read_index_message(st.session_state)
    if saved_message:
        st.success(saved_message)

    repo_url = st.text_input(
        "Public GitHub URL",
        placeholder="https://github.com/owner/repo",
    )
    if st.button("Index repo", type="primary"):
        if not repo_url.strip():
            st.warning("Enter a public https://github.com/owner/repo URL.")
        else:
            clear_index_message(st.session_state)
            with st.spinner("Validating, shallow-cloning, masking secrets, chunking, and embedding..."):
                try:
                    result = _api_post("/repos", {"url": repo_url.strip()})
                    msg = (
                        f"Already indexed at commit `{result['commit_sha'][:10]}`."
                        if result.get("already_indexed")
                        else f"Indexed {result['file_count']} files into {result['chunk_count']} chunks in {result['indexing_duration_ms']} ms."
                    )
                    record_index_message(st.session_state, msg)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

    st.divider()
    st.caption(f"API: `{API_BASE_URL}`")

try:
    repos = _api_get("/repos")
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not connect to RepoViva API at {API_BASE_URL}: {exc}")
    st.info("Start the backend with: `uvicorn app.api.main:app --reload`")
    st.stop()

ready_repos = [r for r in repos if r["status"] == "ready"]
if not ready_repos:
    st.info("No indexed repositories yet. Paste a public GitHub URL in the sidebar to begin.")
    st.stop()

repo_labels = {
    f"{r['owner']}/{r['name']} ({r['commit_sha'][:8]}) — {r['chunk_count']} chunks": r
    for r in ready_repos
}
selected_label = st.selectbox("2. Choose an indexed repository", list(repo_labels.keys()))
selected_repo = repo_labels[selected_label]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Commit SHA", selected_repo["commit_sha"][:10])
col2.metric("Source Files", selected_repo["file_count"])
col3.metric("Chunks", selected_repo["chunk_count"])
col4.metric("Indexing Errors", selected_repo["error_count"])

tab_ask, tab_eval, tab_scan, tab_quiz, tab_router, tab_graph = st.tabs(
    [
        "Ask (Phase 1)",
        "Evaluate (Phase 2)",
        "Scan (Phase 3)",
        "Quiz (Phase 4)",
        "Router (Phase 5)",
        "Code Graph (Phase 6)",
    ]
)

with tab_ask:
    st.subheader("Ask a Question")
    retrieval_mode = st.radio(
        "Retrieval mode",
        ["vector", "keyword", "hybrid", "hybrid_graph"],
        horizontal=True,
        index=2,
    )
    question = st.text_area(
        "Ask about how this codebase works",
        placeholder="Where is authentication validated, or what does the main class do?",
        height=90,
    )
    if st.button("Ask"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Searching chunks and generating cited answer..."):
                try:
                    ans = _api_post(
                        f"/repos/{selected_repo['id']}/ask",
                        {
                            "question": question.strip(),
                            "retrieval_mode": retrieval_mode,
                        },
                        timeout=90.0,
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                    st.stop()

            if ans["abstained"]:
                st.warning(f"**Abstained:** {ans['answer']}")
            else:
                st.markdown(f"### Answer\n{ans['answer']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mode", ans["retrieval_mode"])
            m2.metric("Retrieval Latency", f"{ans['retrieval_latency_ms']} ms")
            m3.metric("LLM Latency", f"{ans['llm_latency_ms']} ms" if ans.get("llm_latency_ms") is not None else "—")
            m4.metric("Total Tokens", ans["total_tokens"] if ans.get("total_tokens") is not None else 0)

            citations = ans.get("citations", [])
            if citations:
                st.subheader("Citations")
                for idx, cite in enumerate(citations, start=1):
                    symbol = f" ({cite['symbol_name']})" if cite.get("symbol_name") else ""
                    title = (
                        f"[{idx}] {cite['file_path']}:{cite['start_line']}-{cite['end_line']}"
                        f"{symbol} @ {cite['commit_sha'][:10]} (score={cite['similarity']})"
                    )
                    with st.expander(title, expanded=(idx == 1)):
                        st.code(cite["content"])
            else:
                st.caption("No supporting citations returned.")

with tab_eval:
    st.subheader("Evaluate Retrieval Modes")
    dataset_path = st.text_input(
        "Dataset JSON path (under eval_data/)",
        value="eval_data/sample_40_questions.json",
    )
    eval_mode = st.selectbox("Mode to run", ["vector", "keyword", "hybrid", "hybrid_graph"], index=2)
    st.info(
        "For full LLM evaluations (with generation, faithfulness, and abstention), run the CLI "
        "so Groq rate limits or long runs never hit the UI timeout:\n\n"
        f"`python -m app.evaluation.cli run --repo-id {selected_repo['id']} --mode {eval_mode} "
        f"--dataset {dataset_path.strip()} --run-generation`"
    )
    if st.button("Run fast retrieval-only evaluation"):
        with st.spinner(f"Running retrieval-only {eval_mode} evaluation..."):
            try:
                _api_post(
                    f"/repos/{selected_repo['id']}/eval",
                    {
                        "retrieval_mode": eval_mode,
                        "dataset_path": dataset_path.strip(),
                        "run_generation": False,
                    },
                    timeout=300.0,
                )
                st.success(f"Completed {eval_mode} retrieval-only evaluation run.")
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

    try:
        eval_runs = _api_get(f"/repos/{selected_repo['id']}/eval")
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        eval_runs = []

    if eval_runs:
        st.subheader("Evaluation History")
        st.dataframe(eval_runs, use_container_width=True)
    else:
        st.info("No evaluation runs recorded yet for this repository.")

with tab_scan:
    st.subheader("Security Scan (Semgrep + Gitleaks)")
    st.caption("Uses RepoViva's own configs only (`scanner_configs/`). Scanner facts are displayed separately from LLM analysis.")
    if st.button("Run security scan"):
        with st.spinner("Cloning safely and running Semgrep + Gitleaks..."):
            try:
                _api_post(f"/repos/{selected_repo['id']}/scan", timeout=300.0)
                st.success("Scan finished. Review scanner statuses and findings below.")
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

    try:
        scan_data = _api_get(f"/repos/{selected_repo['id']}/scans")
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        scan_data = {"scans": [], "findings": []}

    if scan_data["scans"]:
        st.markdown("#### Scanner Runs")
        for s in scan_data["scans"]:
            status_text = f"**{s['scanner']}** — status: `{s['status']}` | findings: `{s['finding_count']}` | config: `{s['config_version']}`"
            if s.get("error_message"):
                st.warning(f"{status_text}\n\n{s['error_message']}")
            else:
                st.info(status_text)

    findings = scan_data.get("findings", [])
    if findings:
        st.markdown("#### Findings")
        for f in findings:
            facts = f["facts"]
            header = (
                f"[{facts['severity']}] {facts['scanner']} / {facts['rule_id']} — "
                f"{facts['file_path']}:{facts['start_line']}-{facts['end_line']}"
            )
            with st.expander(header):
                left, right = st.columns(2)
                with left:
                    st.markdown("**Scanner Facts (Deterministic)**")
                    st.write(facts["raw_message"])
                    st.caption(f"Commit: `{facts['commit_sha'][:10]}`")
                    if facts["snippet_masked"]:
                        st.code(facts["snippet_masked"])
                with right:
                    st.markdown("**LLM Explanation & Recommendation (AI-generated)**")
                    analysis = f.get("llm_analysis")
                    if analysis:
                        st.write(analysis["explanation"])
                        st.markdown(f"**Recommendation:** {analysis['recommendation']}")
                        st.caption(f"Model: `{analysis['model']}`")
                    else:
                        st.caption("No LLM explanation generated yet.")
                        if st.button("Explain with LLM", key=f"explain_{f['id']}"):
                            with st.spinner("Generating explanation..."):
                                try:
                                    _api_post(f"/findings/{f['id']}/explain", timeout=60.0)
                                    st.rerun()
                                except Exception as exc:  # noqa: BLE001
                                    st.error(str(exc))
    else:
        st.info("No security findings stored for this repository yet.")

with tab_quiz:
    st.subheader("Multiple-Choice Quiz (Validated Citations)")
    quiz_topic = st.text_input("Topic", placeholder="authentication, tax calculation, rate limiter...")
    quiz_count = st.slider("Number of questions", min_value=1, max_value=10, value=3)
    if st.button("Generate quiz"):
        if not quiz_topic.strip():
            st.warning("Enter a quiz topic first.")
        else:
            with st.spinner("Generating and validating MCQs..."):
                try:
                    _api_post(
                        f"/repos/{selected_repo['id']}/quizzes",
                        {"topic": quiz_topic.strip(), "count": quiz_count},
                        timeout=120.0,
                    )
                    st.success("Quiz generated and validated.")
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

    try:
        saved_quizzes = _api_get(f"/repos/{selected_repo['id']}/quizzes")
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        saved_quizzes = []

    for qz in saved_quizzes:
        header = (
            f"{qz['topic']} — accepted: {qz['accepted_count']} / rejected: {qz['rejected_count']} "
            f"@ {qz['commit_sha'][:10]}"
        )
        with st.expander(header):
            for idx, q in enumerate(qz.get("questions", []), start=1):
                if q["validation_status"] == "accepted":
                    st.markdown(f"**Q{idx}. {q['question_text']}**")
                    for key in ("A", "B", "C", "D"):
                        if key in q["options"]:
                            st.write(f"- **{key}:** {q['options'][key]}")
                    st.success(f"Correct: **{q['correct_option']}** — {q['explanation']}")
                    if q.get("citation"):
                        cite = q["citation"]
                        st.caption(
                            f"Source: `{cite['file_path']}:{cite['start_line']}-{cite['end_line']}` "
                            f"@ `{cite['commit_sha'][:10]}` — \"{cite['quote']}\""
                        )
                else:
                    st.warning(
                        f"**Rejected Q{idx}:** {q['question_text']}  \n"
                        f"Reason: {q.get('rejection_reason')}"
                    )

with tab_router:
    st.subheader("Query Intent Router")
    st.caption("Uses the measured winning router on the held-out test set (`rule`, accuracy=0.8125, macro_f1=0.8150).")
    route_msg = st.text_input("Test a user message", placeholder="Check this repo for leaked AWS keys")
    if st.button("Classify intent"):
        if not route_msg.strip():
            st.warning("Enter a message first.")
        else:
            try:
                res = _api_post(
                    f"/repos/{selected_repo['id']}/route",
                    {"message": route_msg.strip()},
                    timeout=30.0,
                )
                st.success(
                    f"Intent: **{res['intent']}** | method: `{res['method']}` | confidence: `{res['confidence']}`"
                )
                st.json(res["scores"])
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

with tab_graph:
    st.subheader("Code Graph (Call & Inheritance Edges)")
    symbol_filter = st.text_input("Filter by target symbol (optional)", placeholder="apply_discount")
    try:
        query_suffix = f"?symbol={symbol_filter.strip()}" if symbol_filter.strip() else ""
        graph_data = _api_get(f"/repos/{selected_repo['id']}/graph{query_suffix}")
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        graph_data = None

    if graph_data:
        g1, g2, g3 = st.columns(3)
        g1.metric("Total Edges", graph_data["total_edges"])
        g2.metric("Resolved In-Repo", graph_data["resolved_edges"])
        g3.metric("External / Unresolved", graph_data["unresolved_edges"])
        if graph_data["edges"]:
            st.dataframe(graph_data["edges"], use_container_width=True)
        else:
            st.info("No matching code edges found for this repository.")
