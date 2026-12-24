"""Shared Streamlit cache wrappers, light-theme CSS design system, and sidebar helpers."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.backend import (
    TRACE_DISCLAIMER,
    load_digit_cnn,
    load_mnist_test_offline,
    load_smokers_artifacts,
)
from experiments.exp2_smokers import SmokersModel
from experiments.exp3_digits import DigitCNN
from ltn_mini.knowledge_base import KnowledgeBase


LIGHT_THEME_CSS = """
<style>
/* ---- Page Layout & Typography ---- */
.stApp {
    background-color: #F8FAFC;
    color: #0F172A;
}

.block-container {
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}

h1, h2, h3, h4 {
    color: #0F172A !important;
    letter-spacing: -0.015em;
}

/* ---- Sidebar Polish ---- */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebarNav"] a {
    border-radius: 8px;
    margin: 2px 8px;
    font-weight: 500;
}

[data-testid="stSidebarNav"] a[aria-current="page"] {
    background-color: #EFF6FF;
    color: #1D4ED8 !important;
    font-weight: 600;
}

/* ---- Metric Cards ---- */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

[data-testid="stMetricLabel"] {
    font-size: 0.80rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

[data-testid="stMetricValue"] {
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
}

/* ---- Bordered Containers & Expanders ---- */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-color: #E2E8F0 !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
}

/* ---- Inputs & Selectboxes (high-contrast editable feel) ---- */
[data-testid="stTextInput"] [data-baseweb="input"] {
    background-color: #FFFFFF !important;
    border: 1.5px solid #64748B !important;
    border-radius: 10px !important;
    box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.06);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
}

[data-testid="stTextInput"] [data-baseweb="input"]:focus-within {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.18) !important;
}

[data-testid="stTextInput"] input {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important;
    font-weight: 600 !important;
    font-size: 0.96rem !important;
}

[data-testid="stTextInput"] label p {
    font-weight: 700 !important;
    color: #0F172A !important;
    font-size: 0.92rem !important;
}

[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 10px !important;
}

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background-color: #F1F5F9;
    padding: 4px;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
    color: #475569;
    background-color: transparent;
}

.stTabs [aria-selected="true"] {
    background-color: #FFFFFF !important;
    color: #1D4ED8 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
}

/* ---- Buttons & Page Links ---- */
.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    border: 1px solid #CBD5E1;
    transition: all 0.15s ease;
}

.stButton > button[kind="primary"] {
    background-color: #2563EB;
    border-color: #2563EB;
    color: #FFFFFF;
}

.stButton > button:hover {
    border-color: #2563EB;
    transform: translateY(-1px);
}

[data-testid="stPageLink-NavLink"] {
    border: 1px solid #E2E8F0;
    background-color: #F8FAFC;
    border-radius: 8px;
    padding: 6px 12px;
    font-weight: 600;
    color: #1D4ED8 !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}

[data-testid="stPageLink-NavLink"]:hover {
    background-color: #EFF6FF;
    border-color: #93C5FD;
}

/* ---- Custom Reusable HTML Components ---- */
.ltn-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 65%, #EEF2FF 100%);
    border: 1px solid #DBEAFE;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.06);
}

.ltn-badge {
    display: inline-block;
    background-color: #DBEAFE;
    color: #1E40AF;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
}

.ltn-page-header {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #2563EB;
    border-radius: 12px;
    padding: 12px 18px;
    margin-bottom: 0.65rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.ltn-page-header h1 {
    font-size: 1.55rem !important;
    margin: 0 0 2px 0 !important;
    padding: 0 !important;
}

.ltn-page-header p {
    margin: 0;
    color: #475569;
    font-size: 0.92rem;
}

.ltn-disclaimer {
    background-color: #FFFBEB;
    border: 1px solid #FDE68A;
    border-left: 4px solid #D97706;
    border-radius: 10px;
    padding: 8px 14px;
    color: #78350F;
    font-size: 0.88rem;
    margin-bottom: 0.75rem;
}

.ltn-pill {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
}
.ltn-pill-true { background: #ECFDF5; color: #065F46; border: 1px solid #A7F3D0; }
.ltn-pill-false { background: #FFF1F2; color: #9F1239; border: 1px solid #FECDD3; }
.ltn-pill-uncertain { background: #FFFBEB; color: #92400E; border: 1px solid #FDE68A; }
.ltn-pill-tensor { background: #EEF2FF; color: #3730A3; border: 1px solid #C7D2FE; }
.ltn-pill-neutral { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }

.ltn-sidebar-brand {
    background: linear-gradient(135deg, #EFF6FF 0%, #F8FAFC 100%);
    border: 1px solid #DBEAFE;
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 12px;
}

.ltn-code-chip {
    display: inline-block;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    padding: 2px 7px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.84rem;
    color: #1E293B;
}
</style>
"""


def inject_light_theme() -> None:
    """Inject the unified light-theme CSS design system into the current Streamlit page."""
    st.markdown(LIGHT_THEME_CSS, unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a clean, light-themed page header card with optional category badge."""
    badge_html = (
        f"<div class='ltn-badge'>{html.escape(badge)}</div>" if badge else ""
    )
    st.markdown(
        f"""
        <div class="ltn-page-header">
            {badge_html}
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_banner(extra_note: str | None = None) -> None:
    """Render the mandatory trace scope disclaimer in a clean amber-tinted banner."""
    extra_html = f" {html.escape(extra_note)}" if extra_note else ""
    st.markdown(
        f"<div class='ltn-disclaimer'><strong>Scope Note:</strong> {html.escape(TRACE_DISCLAIMER)}{extra_html}</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_smokers_resources() -> tuple[SmokersModel, KnowledgeBase, dict[str, Any]]:
    """Cached CPU loader for the trained Smokers model and KnowledgeBase."""
    return load_smokers_artifacts()


@st.cache_resource
def get_digit_cnn_resource() -> tuple[DigitCNN, dict[str, Any]]:
    """Cached CPU loader for ``checkpoints/digit_cnn_best.pt`` (``weights_only=True``)."""
    return load_digit_cnn()


@st.cache_resource
def get_mnist_test_resource():
    """Cached offline MNIST test split."""
    return load_mnist_test_offline()


def render_sidebar() -> None:
    """Inject light-theme styling and render shared project info, paper citation, and trace legend."""
    inject_light_theme()
    with st.sidebar:
        st.markdown(
            """
            <div class="ltn-sidebar-brand">
                <div style="font-size:0.72rem; font-weight:700; color:#1D4ED8; text-transform:uppercase; letter-spacing:0.05em;">
                    Neuro-Symbolic AI
                </div>
                <div style="font-size:1.05rem; font-weight:700; color:#0F172A; margin-top:2px;">
                    Logic Tensor Networks
                </div>
                <div style="font-size:0.80rem; color:#475569; margin-top:4px; line-height:1.4;">
                    PyTorch implementation of Badreddine et al., <em>Artificial Intelligence</em> 303 (2022), arXiv:2012.13635.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='ltn-disclaimer' style='font-size:0.82rem; padding:9px 11px;'>"
            f"<strong>Note:</strong> {html.escape(TRACE_DISCLAIMER)}</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Trace & Syntax Legend", expanded=False):
            st.markdown(
                "- **Atom** (`Smokes(a)`): predicate output on embeddings (`[given]` KB fact vs `[learned]`).\n"
                "- **Connectives**: `~` (Not), `&` (And), `|` (Or), `->` (Implies), `<->` (Iff) via Stable Product (`eps=1e-4`).\n"
                "- **Quantifiers**: `forall` (`A'_pME`), `exists` (`A'_pM`) with exponent `p`.\n"
                "- **Guard** (`[d1 + d2 = n]`): symbolic mask showing `kept / total`.\n"
                "- **KB links**: given facts & rules sharing predicate/constants."
            )
