"""Home page for the Logic Tensor Networks (LTN) Explainability Streamlit App."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import streamlit as st

from app.backend import load_json_file
from app.ui_shared import render_disclaimer_banner, render_sidebar

st.set_page_config(
    page_title="LTN Explainability Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()

# ---- Hero Section ----
st.markdown(
    """
    <div class="ltn-hero">
        <div class="ltn-badge">Artificial Intelligence 303 (2022) · arXiv:2012.13635 · PyTorch</div>
        <h1 style="margin:0 0 8px 0; font-size:2.05rem; font-weight:800; color:#0F172A;">
            Logic Tensor Networks — Explainability Studio
        </h1>
        <p style="margin:0 0 14px 0; font-size:1.02rem; color:#334155; max-width:860px; line-height:1.55;">
            A neuro-symbolic workspace uniting deep learning with first-order fuzzy logic (<strong>Real Logic</strong>).
            Every predicate is a neural network, every logical rule is differentiable, and every query produces a full
            step-by-step symbolic trace.
        </p>
        <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center;">
            <span class="ltn-code-chip"><strong>Core Idea:</strong> predicate = neural net</span>
            <span class="ltn-code-chip"><strong>Rule:</strong> fuzzy truth ∈ [0, 1]</span>
            <span class="ltn-code-chip"><strong>Objective:</strong> loss = 1 − SatAgg(K)</span>
            <span class="ltn-code-chip"><strong>Operators:</strong> Stable Product (ε = 1e-4)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---- Experiment Snapshot KPIs ----
e1_path = REPO_ROOT / "results" / "exp1" / "summary.json"
e2_path = REPO_ROOT / "results" / "exp2" / "summary.json"
e3_csv = REPO_ROOT / "results" / "exp3" / "summary.csv"
e4_path = REPO_ROOT / "results" / "exp4" / "summary.json"

k1, k2, k3, k4 = st.columns(4)
if e1_path.is_file():
    s1 = load_json_file(e1_path)
    k1.metric(
        "E1 · Binary Test Acc",
        f"{s1['final']['test_acc_mean'] * 100:.2f}%",
        delta=f"Sat {s1['final']['test_sat_mean']:.3f}",
    )
else:
    k1.metric("E1 · Binary Classification", "Ready")

if e2_path.is_file():
    s2 = load_json_file(e2_path)
    k2.metric(
        "E2 · Smokers SatAgg",
        f"{s2['sat_after']:.4f}",
        delta=f"{s2['sat_after'] - s2['sat_before']:+.4f} vs init",
    )
else:
    k2.metric("E2 · Smokers-Friends-Cancer", "Ready")

if e3_csv.is_file():
    df3 = pd.read_csv(e3_csv)
    row30k = df3[df3["setting"] == "ltn_schedule_30000"]
    row3k = df3[df3["setting"] == "ltn_schedule_3000"]
    val30k = f"{float(row30k.iloc[0]['all_add_mean']) * 100:.2f}%" if not row30k.empty else "N/A"
    val3k = f"{float(row3k.iloc[0]['all_add_mean']) * 100:.2f}%" if not row3k.empty else "N/A"
    k3.metric("E3 · MNIST Add (30k pairs)", val30k, delta=f"3k pairs: {val3k}")
else:
    k3.metric("E3 · Digit Addition", "Ready")

if e4_path.is_file():
    s4 = load_json_file(e4_path)
    opt2_fin = s4["option2_refutation"]["final"]
    k4.metric(
        "E4 · Refutation (A|B |= A)",
        f"({opt2_fin['a']:.2f}, {opt2_fin['b']:.2f})",
        delta="Counterexample found",
    )
else:
    k4.metric("E4 · Refutation", "Ready")

st.write("")
render_disclaimer_banner()

# ---- Architecture Strip ----
st.subheader("How Real Logic Works")
a1, a2, a3 = st.columns(3)
with a1:
    with st.container(border=True):
        st.markdown("#### 1 · Neural Grounding")
        st.markdown(
            "Constants map to embeddings or images (`a..n` ∈ ℝ⁵, MNIST `28×28`). "
            "Predicates like `Smokes(x)` or `digit(x, d)` are neural networks returning truth degrees in `[0, 1]`."
        )
with a2:
    with st.container(border=True):
        st.markdown("#### 2 · Differentiable Logic")
        st.markdown(
            "Connectives (`~`, `&`, `|`, `->`) use **Stable Product** projections (`π0`, `π1`) to prevent vanishing gradients; "
            "quantifiers (`forall`, `exists`) use generalized means (`A'_pME`, `A'_pM`)."
        )
with a3:
    with st.container(border=True):
        st.markdown("#### 3 · Traceable Inference")
        st.markdown(
            "Training minimizes `1 - SatAgg(K)`. At query time, `trace=True` records every sub-formula value, "
            "operator formula, guard mask, and linked KB facts/rules."
        )

st.write("")
st.subheader("Explore the Workspaces")

r1c1, r1c2, r1c3 = st.columns(3)
with r1c1:
    with st.container(border=True):
        st.markdown("##### 📚 Knowledge Base (E2)")
        st.caption(
            "Inspect all Smokers-Friends-Cancer facts and rules `(46)–(57)`, before/after satisfaction, "
            "person truth tables, and the 14×14 friendship matrix."
        )
        st.page_link("pages/1_Knowledge_Base.py", label="Open Knowledge Base", icon="📚", width="stretch")

with r1c2:
    with st.container(border=True):
        st.markdown("##### 🔍 Query & Trace Studio")
        st.caption(
            "Evaluate arbitrary formal queries with instant examples or the visual builder, inspect nested "
            "trace trees, Graphviz DAGs, and KB links."
        )
        st.page_link("pages/2_Query_and_Trace.py", label="Open Query & Trace", icon="🔍", width="stretch")

with r1c3:
    with st.container(border=True):
        st.markdown("##### 📈 Training & Results")
        st.caption(
            "Explore training curves, multi-seed sensitivity, Siamese CNN baselines, and ablations across "
            "Experiments 1, 2, and 3."
        )
        st.page_link("pages/3_Training_and_Results.py", label="Open Training & Results", icon="📈", width="stretch")

r2c1, r2c2, _ = st.columns(3)
with r2c1:
    with st.container(border=True):
        st.markdown("##### 🔢 Digit Addition Demo (E3)")
        st.caption(
            "Pick offline MNIST test pairs, inspect CNN digit distributions learned from sum labels alone, "
            "and trace guarded `exists d1, d2 [d1 + d2 = n]` pairs."
        )
        st.page_link("pages/4_Digit_Addition.py", label="Open Digit Addition", icon="🔢", width="stretch")

with r2c2:
    with st.container(border=True):
        st.markdown("##### ⚖️ Reasoning by Refutation (E4)")
        st.caption(
            "Compare Querying After Learning (Option 1) vs Reasoning by Refutation (Option 2) on `A | B |= A`, "
            "plus 10-seed random-init ablations."
        )
        st.page_link("pages/5_Refutation_E4.py", label="Open Refutation (E4)", icon="⚖️", width="stretch")
