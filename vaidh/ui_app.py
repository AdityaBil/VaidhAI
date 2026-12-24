"""Shared Streamlit application runner for Vaidh (used by streamlit_app.py and app.py)."""
from __future__ import annotations

import streamlit as st

from . import config, ui_documents, ui_reranker, ui_review, ui_search
from .matter_access import CLIENTS, MatterAccess
from .search import SearchEngine
from .ui_common import hero_header, inject_theme


@st.cache_resource(show_spinner="Loading local CPU search indexes…")
def get_engine() -> SearchEngine:
    return SearchEngine()


def _short_client_name(matter_id: str) -> str:
    return {
        "matter-a": "Client A · Aster / Horizon",
        "matter-b": "Client B · Malabar / Coastal",
    }.get(matter_id, CLIENTS[matter_id]["label"])


def run_app() -> None:
    config.ensure_dirs()
    inject_theme()
    access = MatterAccess()
    engine = get_engine()

    if st.session_state.pop("_reset_to_matter_a", False):
        st.session_state["client_folder"] = "matter-a"
        st.session_state["a_version_radio"] = "v1"

    with st.sidebar:
        st.markdown(
            """
            <div class="vaidh-side-brand">
              <h4>Vaidh Workspace</h4>
              <p>Local CPU &middot; Matter-isolated</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        client = st.radio(
            "Active matter",
            list(CLIENTS.keys()),
            format_func=_short_client_name,
            key="client_folder",
        )
        active_ver: str | None = None
        if client == "matter-a":
            current = access.active_version("matter-a", "matter-a-response")
            choice = st.radio(
                "Reply version",
                ["v1", "v2"],
                index=0 if current == "v1" else 1,
                format_func=lambda v: "v1 · 28 Mar (original)" if v == "v1" else "v2 · 30 Mar (corrected)",
                key="a_version_radio",
            )
            if choice != current:
                access.set_active_version("matter-a", "matter-a-response", choice)
                st.rerun()
            active_ver = choice
            if choice == "v2":
                st.caption("✓ **v2 active** — old v1 citations still resolve to immutable v1.")
            else:
                st.caption("Starting reply (28 Mar). Switch to v2 to compare revisions.")
        else:
            st.caption("✓ **Isolated** — Client A files, meetings, and caches are blocked.")

        st.divider()
        with st.expander("System & model info"):
            records = int(engine.meta.get("records", 244))
            words = engine.meta.get("words")
            chunks = int(engine.meta.get("chunks", 6864))
            words_txt = f" · {int(words):,} words" if isinstance(words, (int, float)) else ""
            st.markdown(
                f"- **Corpus:** {records:,} records{words_txt} · {chunks:,} passages\n"
                "- **Dense:** `BAAI/bge-base-en-v1.5` (768-d, 512 tok)\n"
                "- **Sparse:** BM25 (`k1=1.2`, `b=0.75`)\n"
                "- **Reranker:** Pairwise `zclean7`\n"
                "- **Meeting model:** `bge-base` (0.8306 F1)\n"
                "- **APIs:** None (zero external calls)"
            )
            st.caption("Synthetic assessment pack — not legal advice.")

        if st.button("Reset demo state", use_container_width=True, key="reset_demo"):
            access.clear_cache()
            access.set_active_version("matter-a", "matter-a-response", "v1")
            access.set_active_version("matter-a", "matter-a-petition", "v1")
            access.set_active_version("matter-b", "matter-b-note", "v1")
            access.set_active_version("matter-b", "matter-b-response", "v1")
            st.session_state.pop("search_run", None)
            st.session_state.pop("selected_source", None)
            st.session_state.pop("uploaded_docs", None)
            st.session_state["_reset_to_matter_a"] = True
            st.rerun()

    hero_header(
        client_label=_short_client_name(client),
        active_version=active_ver,
        corpus_records=int(engine.meta.get("records", 244)),
        corpus_chunks=int(engine.meta.get("chunks", 6864)),
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Documents",
        "Search",
        "Reranker",
        "Client Review",
    ])
    with tab1:
        ui_documents.render(access, client)
    with tab2:
        ui_search.render(engine, access, client)
    with tab3:
        ui_reranker.render()
    with tab4:
        ui_review.render(access, client, engine)
