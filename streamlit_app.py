"""Dedicated Streamlit deployment entry point for Vaidh.

Deploy directly with: streamlit run streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="Vaidh — Legal Evidence & Evaluation Workspace",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from vaidh.ui_app import run_app  # noqa: E402

if __name__ == "__main__":
    run_app()
