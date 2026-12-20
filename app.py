"""Vaidh local application entry point (Streamlit).

Run: streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from vaidh import config, ui_documents, ui_reranker, ui_review, ui_search
from vaidh.matter_access import CLIENTS, MatterAccess
from vaidh.search import SearchEngine

st.set_page_config(page_title="Vaidh — local legal evidence workspace", layout="wide")


@st.cache_resource(show_spinner=False)
def get_engine() -> SearchEngine:
    return SearchEngine()


def main() -> None:
    config.ensure_dirs()
    access = MatterAccess()
    engine = get_engine()

    st.title("Vaidh — local legal evidence workspace")
    st.caption("Applied AI assignment baseline. Synthetic assessment material, not verified legal advice or a certification of current law. CPU-only, local models, no login or paid API.")

    with st.sidebar:
        st.header("Matter and version")
        client = st.radio("Client folder", list(CLIENTS.keys()), format_func=lambda m: CLIENTS[m]["label"], key="client_folder")
        if client == "matter-a":
            current = access.active_version("matter-a", "matter-a-response")
            choice = st.radio("Client A reply used now", ["v1", "v2"], index=0 if current == "v1" else 1,
                              format_func=lambda v: f"response_{v}.pdf ({'original 28 March' if v == 'v1' else 'corrected 30 March'})",
                              key="a_version_radio")
            if choice != current:
                access.set_active_version("matter-a", "matter-a-response", choice)
                st.rerun()
            if choice == "v2":
                st.info("Corrected reply v2 is current. Old citations still open v1 and show that a newer copy exists.")
            else:
                st.info("Original reply v1 is current at start. Select v2 to make the corrected reply current.")
        else:
            st.info("Matter B is selected. Client A's documents, meeting transcript, minutes and cached outputs are not accessible here.")
        st.divider()
        if st.button("Reset demo state (v1 active, clear caches)", key="reset_demo"):
            access.clear_cache()
            access.set_active_version("matter-a", "matter-a-response", "v1")
            access.set_active_version("matter-a", "matter-a-petition", "v1")
            access.set_active_version("matter-b", "matter-b-note", "v1")
            access.set_active_version("matter-b", "matter-b-response", "v1")
            st.session_state.pop("search_run", None)
            st.rerun()
        st.caption("Shared public law: 244 records / 1,000,000 words. Private files, meetings, minutes and caches are scoped to the selected client folder.")

    tab1, tab2, tab3, tab4 = st.tabs(["1 · Documents & OCR", "2 · Search & Answer", "3 · Reranker", "4 · Client Review & Meetings"])
    with tab1:
        ui_documents.render(access, client)
    with tab2:
        ui_search.render(engine, access, client)
    with tab3:
        ui_reranker.render()
    with tab4:
        ui_review.render(access, client, engine)


if __name__ == "__main__":
    main()
