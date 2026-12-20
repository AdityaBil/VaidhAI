"""Shared Streamlit UI helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from . import config
from .utils import read_json


def load_json(path: Path, label: str, command: str) -> Any | None:
    if not Path(path).exists():
        st.warning(f"{label} is missing. Run: `{command}`")
        return None
    try:
        return read_json(path)
    except Exception as exc:
        st.error(f"Could not read {label}: {exc}")
        return None


def show_citation(c: dict[str, Any], key_prefix: str = "cit") -> None:
    """Expander that opens the exact source passage and its location metadata."""
    label = f"Open source [{c['index']}] — {c.get('document_id')} ({c.get('chunk_id')})"
    with st.expander(label):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Document:** {c.get('document_id')} — {c.get('title')}")
            st.write(f"**Type / court / date:** {c.get('document_type')} / {c.get('court') or 'missing metadata'} / {c.get('decision_date') or 'missing metadata'}")
            st.write(f"**Supplied text version hash:** `{c.get('text_sha256')}`")
        with col2:
            st.write(f"**Passage ID:** `{c.get('chunk_id')}`")
            st.write(f"**Character offsets:** {c.get('offset_start')}–{c.get('offset_end')} (zero-based Unicode, end-exclusive)")
            if c.get("page") is not None:
                st.write(f"**Supplied statute PDF page:** {c.get('page')} (viewer page count; source map from corpus)")
            else:
                st.write("**PDF page:** not available for judgments; use the supplied clean text and offsets.")
            st.write(f"**Retrieval source:** {c.get('retrieval_source', 'search')}")
            if c.get("graph_path"):
                st.write("**Graph path:** " + " → ".join(f"{p['source']} -[{p['type']}]-> {p['target']}" for p in c["graph_path"]))
        st.write("**Source link:** `" + str(c.get("source_link")) + "`")
