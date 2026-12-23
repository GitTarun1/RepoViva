"""Simple Streamlit screen for Phase 1: index a GitHub repo and ask cited questions."""

import os
import httpx
import streamlit as st

from app.ui.state import (
    clear_index_message,
    pop_or_read_index_message,
    record_index_message,
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _api_get(path: str):
    response = httpx.get(f"{API_BASE_URL}{path}", timeout=30.0)
    response.raise_for_status()
    return response.json()


def _api_post(path: str, payload: dict, timeout: float = 300.0):
    response = httpx.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
    if response.status_code >= 400:
        detail = response.json().get("detail", response.text) if response.headers.get("content-type", "").startswith("application/json") else response.text
        raise RuntimeError(f"HTTP {response.status_code}: {detail}")
    return response.json()


st.set_page_config(page_title="RepoViva — Ask (Phase 1)", layout="wide")
st.title("RepoViva")
st.caption("Phase 1: Paste a public GitHub repository URL, index Python/Java code, and ask grounded questions with exact commit citations.")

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

st.divider()
st.subheader("3. Ask a Question")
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
                    {"question": question.strip()},
                    timeout=90.0,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
                st.stop()

        if ans["abstained"]:
            st.warning(f"**Abstained:** {ans['answer']}")
        else:
            st.markdown(f"### Answer\n{ans['answer']}")

        m1, m2, m3 = st.columns(3)
        m1.metric("Retrieval Latency", f"{ans['retrieval_latency_ms']} ms")
        m2.metric("LLM Latency", f"{ans['llm_latency_ms']} ms" if ans.get("llm_latency_ms") is not None else "—")
        m3.metric("Total Tokens", ans["total_tokens"] if ans.get("total_tokens") is not None else 0)

        citations = ans.get("citations", [])
        if citations:
            st.subheader("Citations")
            for idx, cite in enumerate(citations, start=1):
                symbol = f" ({cite['symbol_name']})" if cite.get("symbol_name") else ""
                title = (
                    f"[{idx}] {cite['file_path']}:{cite['start_line']}-{cite['end_line']}"
                    f"{symbol} @ {cite['commit_sha'][:10]} (sim={cite['similarity']})"
                )
                with st.expander(title, expanded=(idx == 1)):
                    st.code(cite["content"])
        else:
            st.caption("No supporting citations returned.")
