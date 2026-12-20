"""Shared Streamlit UI helpers, theme styling, and reusable legal-tech components."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from . import config
from .utils import read_json


def inject_theme() -> None:
    """Inject refined legal-tech CSS styling across cards, metrics, tabs, sidebar, and typography."""
    st.markdown(
        """
        <style>
        /* Layout & typography */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
            color: #0F172A;
        }

        /* Hero banner */
        .vaidh-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 60%, #1E3A8A 100%);
            border: 1px solid #334155;
            border-left: 5px solid #D97706;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.15rem;
            color: #F8FAFC;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.10);
        }
        .vaidh-hero-top {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
        }
        .vaidh-hero-title {
            font-size: 1.6rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            color: #FFFFFF;
        }
        .vaidh-hero-sub {
            font-size: 0.88rem;
            color: #CBD5E1;
            margin: 0.35rem 0 0.75rem 0;
            line-height: 1.45;
        }
        .vaidh-badges {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .vaidh-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.12);
            color: #F1F5F9;
            border: 1px solid rgba(255, 255, 255, 0.18);
        }
        .vaidh-badge-gold {
            background: rgba(217, 119, 6, 0.22);
            border-color: rgba(245, 158, 11, 0.50);
            color: #FEF3C7;
        }
        .vaidh-badge-green {
            background: rgba(16, 185, 129, 0.20);
            border-color: rgba(52, 211, 153, 0.45);
            color: #D1FAE5;
        }

        /* Section headers */
        .vaidh-sec {
            margin: 0.85rem 0 0.6rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1.5px solid #E2E8F0;
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
        }
        .vaidh-sec h3 {
            margin: 0;
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
        }
        .vaidh-sec-sub {
            font-size: 0.82rem;
            color: #475569;
            margin: 0.2rem 0 0.65rem 0;
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.8rem 0.95rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            color: #0F172A !important;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: #E2E8F0;
            padding: 0.3rem;
            border-radius: 12px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 0.48rem 0.95rem;
            font-weight: 600;
            font-size: 0.88rem;
            color: #334155;
            background: transparent;
        }
        .stTabs [aria-selected="true"] {
            background: #FFFFFF !important;
            color: #1E3A8A !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.10);
        }

        /* Expanders & containers */
        [data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            margin-bottom: 0.45rem;
        }

        /* Answer callout */
        .vaidh-answer-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #1E3A8A;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin: 0.5rem 0 0.8rem 0;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
            line-height: 1.58;
            font-size: 0.96rem;
            color: #0F172A;
        }
        .vaidh-answer-warn {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 5px solid #D97706;
            border-radius: 12px;
            padding: 0.95rem 1.15rem;
            margin: 0.5rem 0 0.8rem 0;
            color: #78350F;
        }

        /* Sidebar polish */
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .vaidh-side-brand {
            padding: 0.7rem 0.85rem;
            background: #F1F5F9;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #1E3A8A;
            border-radius: 10px;
            margin-bottom: 0.8rem;
        }
        .vaidh-side-brand h4 {
            margin: 0;
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
        }
        .vaidh-side-brand p {
            margin: 0.2rem 0 0 0;
            font-size: 0.77rem;
            color: #475569;
        }

        /* Status pills */
        .vaidh-pill {
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
        }
        .vaidh-pill-blue { background: #DBEAFE; color: #1E40AF; }
        .vaidh-pill-green { background: #D1FAE5; color: #065F46; }
        .vaidh-pill-amber { background: #FEF3C7; color: #92400E; }
        .vaidh-pill-slate { background: #E2E8F0; color: #334155; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero_header(client_label: str, active_version: str | None, corpus_records: int = 244, corpus_chunks: int = 6864) -> None:
    ver_badge = (
        f"<span class='vaidh-badge vaidh-badge-gold'>Reply Version: {html.escape(active_version)}</span>"
        if active_version
        else "<span class='vaidh-badge vaidh-badge-green'>Matter B Isolated</span>"
    )
    st.markdown(
        f"""
        <div class="vaidh-hero">
          <div class="vaidh-hero-top">
            <h1 class="vaidh-hero-title">Vaidh — Legal Evidence &amp; Evaluation Workspace</h1>
            <div class="vaidh-badges">
              <span class="vaidh-badge vaidh-badge-green">{html.escape(client_label)}</span>
              {ver_badge}
              <span class="vaidh-badge">CPU-Only &amp; Local</span>
            </div>
          </div>
          <p class="vaidh-hero-sub">
            Auditable legal retrieval, matter-isolated evidence review, claim verification, and meeting minutes
            over {corpus_records:,} public records ({corpus_chunks:,} passages). Synthetic assessment pack — not legal advice.
          </p>
          <div class="vaidh-badges">
            <span class="vaidh-badge">Dense: BAAI/bge-base-en-v1.5 (768-d, 512 tok)</span>
            <span class="vaidh-badge">Sparse: BM25 (k1=1.2, b=0.75)</span>
            <span class="vaidh-badge">Reranker: Pairwise zclean7</span>
            <span class="vaidh-badge">Meeting Classifier: bge-base (0.8306 F1)</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str | None = None, badge: str | None = None) -> None:
    badge_html = f"<span class='vaidh-pill vaidh-pill-blue'>{html.escape(badge)}</span>" if badge else ""
    st.markdown(f"<div class='vaidh-sec'><h3>{html.escape(title)}</h3>{badge_html}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<p class='vaidh-sec-sub'>{html.escape(subtitle)}</p>", unsafe_allow_html=True)


def render_answer_box(text: str, is_warning: bool = False) -> None:
    cls = "vaidh-answer-warn" if is_warning else "vaidh-answer-card"
    st.markdown(f"<div class='{cls}'>{html.escape(text)}</div>", unsafe_allow_html=True)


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
