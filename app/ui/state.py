"""Small UI session-state helpers (kept separate from Streamlit widgets for unit testing)."""

from collections.abc import MutableMapping

INDEX_MESSAGE_KEY = "last_index_message"


def record_index_message(state: MutableMapping, message: str) -> None:
    """Persist the latest indexing feedback message across st.rerun()."""
    state[INDEX_MESSAGE_KEY] = message


def clear_index_message(state: MutableMapping) -> None:
    """Clear any previously stored indexing feedback message."""
    state.pop(INDEX_MESSAGE_KEY, None)


def pop_or_read_index_message(state: MutableMapping) -> str | None:
    """Return the persisted indexing feedback message without erasing it."""
    return state.get(INDEX_MESSAGE_KEY)
