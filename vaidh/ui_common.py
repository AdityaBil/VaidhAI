"""Shared Streamlit UI helpers, minimal theme styling, and reusable components."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import streamlit as st

from .utils import read_json


def inject_theme() -> None:
    """Inject calm, minimal light styling across layout, tabs, metrics, cards, and sidebar."""
    st.markdown(
        """
        <style>
        /* Layout & spacing (clears top toolbar and bottom-right cloud badge) */
        [data-testid="stMainBlockContainer"],
        .block-container {
            padding-top: 3.25rem;
            padding-bottom: 4.5rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1180px;
        }
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", Roboto, sans-serif;
            color: #0F172A;
        }

        /* Minimal top header */
        .vaidh-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: flex-end;
            gap: 0.75rem 1.25rem;
            padding-bottom: 0.9rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid #E2E8F0;
        }
        .vaidh-title {
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.2;
            color: #0F172A;
        }
        .vaidh-subtitle {
            margin: 0.25rem 0 0 0;
            font-size: 0.88rem;
            color: #64748B;
            line-height: 1.4;
        }
        .vaidh-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.4rem;
            align-items: center;
        }

        /* Pills & badges */
        .vaidh-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            line-height: 1.3;
            white-space: nowrap;
            flex-shrink: 0;
            border: 1px solid transparent;
        }
        .vaidh-pill-blue { background: #EFF6FF; color: #1E40AF; border-color: #BFDBFE; }
        .vaidh-pill-green { background: #ECFDF5; color: #065F46; border-color: #A7F3D0; }
        .vaidh-pill-amber { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
        .vaidh-pill-slate { background: #F1F5F9; color: #475569; border-color: #E2E8F0; }

        /* Section headers */
        .vaidh-sec {
            margin: 0.5rem 0 0.25rem 0;
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
        }
        .vaidh-sec h3 {
            margin: 0;
            font-size: 1.08rem;
            font-weight: 650;
            letter-spacing: -0.01em;
            color: #0F172A;
        }
        .vaidh-sec-sub {
            font-size: 0.84rem;
            color: #64748B;
            margin: 0 0 0.9rem 0;
            line-height: 1.45;
        }

        /* Clean underline tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 1.35rem;
            background: transparent;
            border-bottom: 1px solid #E2E8F0;
            padding: 0;
            border-radius: 0;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 0.55rem 0.1rem;
            font-size: 0.9rem;
            font-weight: 500;
            color: #64748B;
            background: transparent;
            border: none;
            border-bottom: 2px solid transparent;
            border-radius: 0;
            white-space: nowrap;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #0F172A;
        }
        .stTabs [aria-selected="true"] {
            color: #0F172A !important;
            font-weight: 600 !important;
            background: transparent !important;
            border-bottom: 2px solid #1E3A8A !important;
        }
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            display: none !important;
        }
        /* Subtle hierarchy for nested sub-tabs */
        .stTabs .stTabs [data-baseweb="tab-list"] {
            gap: 1rem;
        }
        .stTabs .stTabs [data-baseweb="tab"] {
            font-size: 0.84rem;
            padding: 0.42rem 0.08rem;
        }
        .stTabs .stTabs [aria-selected="true"] {
            border-bottom: 2px solid #475569 !important;
        }

        /* Flat, airy metric cards (prevent ellipsis truncation) */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: none;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] > div,
        [data-testid="stMetricLabel"] p {
            font-size: 0.72rem !important;
            font-weight: 600 !important;
            color: #64748B !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div {
            font-size: 1.4rem !important;
            font-weight: 700 !important;
            color: #0F172A !important;
            line-height: 1.25 !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        @media (max-width: 960px) {
            [data-testid="stMetric"] {
                padding: 0.65rem 0.7rem;
            }
            [data-testid="stMetricLabel"],
            [data-testid="stMetricLabel"] > div,
            [data-testid="stMetricLabel"] p {
                font-size: 0.64rem !important;
                letter-spacing: 0.02em;
                word-break: normal !important;
                overflow-wrap: normal !important;
            }
            [data-testid="stMetricValue"],
            [data-testid="stMetricValue"] > div {
                font-size: 1.12rem !important;
            }
        }

        /* Expanders & bordered containers */
        [data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            margin-bottom: 0.5rem;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 12px !important;
            border-color: #E2E8F0 !important;
            background: #FFFFFF;
        }

        /* Answer callouts */
        .vaidh-answer-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 3px solid #1E3A8A;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin: 0.45rem 0 0.75rem 0;
            line-height: 1.6;
            font-size: 0.95rem;
            color: #0F172A;
        }
        .vaidh-answer-warn {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 3px solid #D97706;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin: 0.45rem 0 0.75rem 0;
            line-height: 1.55;
            font-size: 0.94rem;
            color: #78350F;
        }

        /* Compact rank comparison cards */
        .vaidh-rank-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            font-size: 0.84rem;
            line-height: 1.5;
        }
        .vaidh-rank-card h5 {
            margin: 0 0 0.45rem 0;
            font-size: 0.82rem;
            font-weight: 650;
            color: #0F172A;
        }
        .vaidh-rank-row {
            padding: 0.28rem 0;
            border-top: 1px solid #F1F5F9;
            color: #334155;
        }

        /* Sidebar polish */
        [data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .vaidh-side-brand {
            padding: 0.15rem 0 0.75rem 0;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 0.9rem;
        }
        .vaidh-side-brand h4 {
            margin: 0;
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            color: #0F172A;
        }
        .vaidh-side-brand p {
            margin: 0.2rem 0 0 0;
            font-size: 0.76rem;
            color: #64748B;
        }
        .vaidh-side-status {
            margin-top: 0.35rem;
            font-size: 0.78rem;
            color: #475569;
            line-height: 1.45;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def hero_header(
    client_label: str,
    active_version: str | None,
    corpus_records: int = 244,
    corpus_chunks: int = 6864,
) -> None:
    """Minimal light top bar showing active matter and version without heavy badge clutter."""
    ver_pill = (
        f"<span class='vaidh-pill vaidh-pill-amber'>Reply {html.escape(active_version)}</span>"
        if active_version
        else "<span class='vaidh-pill vaidh-pill-green'>Isolated</span>"
    )
    st.markdown(
        f"""
        <div class="vaidh-header">
          <div>
            <h1 class="vaidh-title">Vaidh</h1>
            <p class="vaidh-subtitle">
              Legal evidence &amp; evaluation workspace &middot; {corpus_records:,} public records &middot; {corpus_chunks:,} passages
            </p>
          </div>
          <div class="vaidh-pills">
            <span class="vaidh-pill vaidh-pill-blue">{html.escape(client_label)}</span>
            {ver_pill}
            <span class="vaidh-pill vaidh-pill-slate">Local CPU</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str | None = None, badge: str | None = None) -> None:
    badge_html = f"<span class='vaidh-pill vaidh-pill-slate'>{html.escape(badge)}</span>" if badge else ""
    st.markdown(f"<div class='vaidh-sec'><h3>{html.escape(title)}</h3>{badge_html}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<p class='vaidh-sec-sub'>{html.escape(subtitle)}</p>", unsafe_allow_html=True)


def render_answer_box(text: str, is_warning: bool = False) -> None:
    cls = "vaidh-answer-warn" if is_warning else "vaidh-answer-card"
    st.markdown(f"<div class='{cls}'>{html.escape(text)}</div>", unsafe_allow_html=True)


def short_hash(value: str | None, length: int = 12) -> str:
    if not value:
        return "—"
    return f"{value[:length]}…" if len(value) > length else value


def humanize_label(value: Any) -> str:
    if value is None or value == "":
        return "—"
    text = str(value).replace("_", " ").strip()
    return text[:1].upper() + text[1:] if text else "—"


def format_filters(flt: dict[str, Any] | None) -> str:
    if not flt:
        return "None"
    parts = []
    if flt.get("court"):
        parts.append(f"Court: {flt['court']}")
    if flt.get("date_to"):
        parts.append(f"Before: {flt['date_to']}")
    if flt.get("doc_type"):
        parts.append(f"Type: {humanize_label(flt['doc_type'])}")
    return " · ".join(parts) if parts else "No filters (all public records)"


def format_dict_bullets(data: Any) -> str:
    if isinstance(data, dict):
        lines = []
        for k, v in data.items():
            if isinstance(v, dict):
                nested = "; ".join(f"{humanize_label(nk)}: {nv}" for nk, nv in v.items())
                lines.append(f"- **{humanize_label(k)}:** {nested}")
            elif isinstance(v, list):
                lines.append(f"- **{humanize_label(k)}:** {', '.join(str(x) for x in v) if v else 'none'}")
            else:
                lines.append(f"- **{humanize_label(k)}:** {v}")
        return "\n".join(lines)
    return str(data)


def format_inline_summary(data: Any) -> str:
    if not data:
        return "none"
    if isinstance(data, dict):
        return ", ".join(f"{humanize_label(k)}: {v}" for k, v in data.items())
    if isinstance(data, list):
        return ", ".join(str(x) for x in data)
    return str(data)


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
    label = f"[{c['index']}] {c.get('document_id')} · {c.get('chunk_id')}"
    with st.expander(label):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Document:** {c.get('document_id')} — {c.get('title')}")
            st.markdown(
                f"**Type:** {humanize_label(c.get('document_type'))}  \n"
                f"**Court:** {c.get('court') or 'missing'}  \n"
                f"**Date:** {c.get('decision_date') or 'missing'}"
            )
            st.caption(f"Text hash: `{short_hash(c.get('text_sha256'), 16)}`")
        with col2:
            st.markdown(f"**Passage:** `{c.get('chunk_id')}`")
            st.markdown(f"**Offsets:** {c.get('offset_start')}–{c.get('offset_end')}")
            page_txt = str(c.get("page")) if c.get("page") is not None else "n/a (use offsets)"
            st.markdown(f"**PDF page:** {page_txt}")
            st.markdown(f"**Source:** {humanize_label(c.get('retrieval_source', 'search'))}")
        if c.get("graph_path"):
            path_txt = " → ".join(f"{p['source']} -[{p['type']}]-> {p['target']}" for p in c["graph_path"])
            st.caption(f"Graph path: {path_txt}")
        st.caption(f"Link: `{c.get('source_link')}`")
