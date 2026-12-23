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
