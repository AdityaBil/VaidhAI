"""Vaidh local application entry point (Streamlit).

Run: streamlit run app.py  (or streamlit run streamlit_app.py for direct deployment)
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Vaidh — Legal Evidence & Evaluation Workspace",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from vaidh.ui_app import run_app  # noqa: E402


def main() -> None:
    run_app()


if __name__ == "__main__":
    main()
