"""Session-state backed storage behind a tiny interface. To add persistence later,
implement the same methods with SQLite/Supabase and swap `get_store()`."""
from __future__ import annotations
import streamlit as st

_KEYS = ["raw", "validation", "features", "unscored", "predictions", "prep_stats", "labels"]


class SessionStore:
    def get(self, key, default=None):
        return st.session_state.get(f"store_{key}", default)

    def set(self, key, value):
        st.session_state[f"store_{key}"] = value

    def clear_from(self, key):
        """Invalidate downstream results (e.g. new upload invalidates predictions)."""
        order = ["features", "predictions"]
        if key in order:
            for k in order[order.index(key):]:
                st.session_state.pop(f"store_{k}", None)
        if key == "features":
            st.session_state.pop("store_unscored", None)


def get_store() -> SessionStore:
    return SessionStore()
