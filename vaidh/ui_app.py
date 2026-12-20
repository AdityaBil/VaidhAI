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


def run_app() -> None:
    config.ensure_dirs()
    inject_theme()
    access = MatterAccess()
    engine = get_engine()

    with st.sidebar:
        st.markdown(
            """
            <div class="vaidh-side-brand">
              <h4>Vaidh Workspace</h4>
              <p>Local CPU &bull; Zero External APIs &bull; Matter-Isolated</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Matter & Version Control")
        client = st.radio(
            "Client folder",
            list(CLIENTS.keys()),
            format_func=lambda m: CLIENTS[m]["label"],
            key="client_folder",
        )
        active_ver: str | None = None
        if client == "matter-a":
            current = access.active_version("matter-a", "matter-a-response")
            choice = st.radio(
                "Client A reply active version",
                ["v1", "v2"],
                index=0 if current == "v1" else 1,
                format_func=lambda v: f"response_{v}.pdf ({'original 28 Mar' if v == 'v1' else 'corrected 30 Mar'})",
                key="a_version_radio",
            )
            if choice != current:
                access.set_active_version("matter-a", "matter-a-response", choice)
                st.rerun()
            active_ver = choice
            if choice == "v2":
                st.success("**v2 active** — Old v1 citations still resolve to immutable v1 with a newer-copy notice.")
            else:
                st.info("**v1 active** — Default starting reply (28 March). Switch to v2 to compare revisions.")
        else:
            st.success("**Matter B isolated** — Client A documents, meeting transcript, minutes, and caches are blocked.")

        st.divider()
        if st.button("Reset demo state (v1, clear caches)", use_container_width=True, key="reset_demo"):
            access.clear_cache()
            access.set_active_version("matter-a", "matter-a-response", "v1")
            access.set_active_version("matter-a", "matter-a-petition", "v1")
            access.set_active_version("matter-b", "matter-b-note", "v1")
            access.set_active_version("matter-b", "matter-b-response", "v1")
            st.session_state.pop("search_run", None)
            st.session_state.pop("selected_source", None)
            st.rerun()

        st.caption(
            "Shared public law: 244 records / 1,000,000 words (6,864 passages). "
            "Private PDFs, meetings, minutes, and caches stay strictly scoped to the selected client."
        )

    hero_header(
        client_label=CLIENTS[client]["label"],
        active_version=active_ver,
        corpus_records=int(engine.meta.get("records", 244)),
        corpus_chunks=int(engine.meta.get("chunks", 6864)),
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "1 · Documents & OCR",
        "2 · Search & Answer",
        "3 · Passage Reranker",
        "4 · Client Review & Meetings",
    ])
    with tab1:
        ui_documents.render(access, client)
    with tab2:
        ui_search.render(engine, access, client)
    with tab3:
        ui_reranker.render()
    with tab4:
        ui_review.render(access, client, engine)
