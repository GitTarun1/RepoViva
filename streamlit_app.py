"""Single-process entrypoint for Streamlit Community Cloud (API + UI)."""

import os
import runpy
import threading
import time

import httpx
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
import uvicorn

API_HOST = "127.0.0.1"
API_PORT = 8000
HEALTH_URL = f"http://{API_HOST}:{API_PORT}/health"
HEALTH_TIMEOUT_SECONDS = 60.0


def _load_secrets_into_env() -> None:
    """Copy top-level Streamlit secrets into os.environ before importing app code."""
    try:
        secrets = dict(st.secrets)
    except (StreamlitSecretNotFoundError, FileNotFoundError):
        return

    for key, value in secrets.items():
        if isinstance(value, (dict, list)):
            continue
        os.environ.setdefault(str(key), str(value))


@st.cache_resource(show_spinner=False)
def _start_api_server() -> dict:
    """Start the FastAPI backend on 127.0.0.1:8000 once in a background thread."""
    state: dict = {"error": None, "thread": None, "healthy": False}

    def _run() -> None:
        try:
            config = uvicorn.Config(
                "app.api.main:app",
                host=API_HOST,
                port=API_PORT,
                log_level="warning",
            )
            server = uvicorn.Server(config)
            server.run()
        except (Exception, SystemExit) as exc:  # noqa: BLE001
            state["error"] = str(exc) or type(exc).__name__

    thread = threading.Thread(target=_run, name="repoviva-api", daemon=True)
    state["thread"] = thread
    thread.start()
    return state


def _wait_for_health(state: dict, timeout_seconds: float = HEALTH_TIMEOUT_SECONDS) -> str | None:
    """Poll /health until it returns 200. Returns an error message on failure, else None."""
    deadline = time.monotonic() + timeout_seconds
    last_error = "No response yet."

    while time.monotonic() < deadline:
        if state.get("error"):
            return f"API server failed to start: {state['error']}"
        thread: threading.Thread | None = state.get("thread")
        if thread is not None and not thread.is_alive():
            return "API server exited before passing its health check."

        try:
            response = httpx.get(HEALTH_URL, timeout=2.0)
            if response.status_code == 200:
                return None
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
        except httpx.HTTPError as exc:
            last_error = str(exc)

        time.sleep(0.5)

    return f"Timed out waiting for API health check at {HEALTH_URL} ({last_error})."


_load_secrets_into_env()
server_state = _start_api_server()
if not server_state.get("healthy"):
    startup_error = _wait_for_health(server_state)
    if startup_error is not None:
        _start_api_server.clear()
        st.error(f"Could not start RepoViva backend: {startup_error}")
        if st.button("Retry startup"):
            st.rerun()
        st.stop()
    server_state["healthy"] = True

runpy.run_module("app.ui.app", run_name="__main__")
