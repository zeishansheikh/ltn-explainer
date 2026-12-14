"""Home page for the Logic Tensor Networks (LTN) Explainability Streamlit App."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from app.backend import TRACE_DISCLAIMER
from app.ui_shared import render_sidebar

st.set_page_config(page_title="LTN Explainability UI", page_icon="🧠", layout="wide")
render_sidebar()

st.title("Logic Tensor Networks (LTN) — Explainability UI")

st.markdown(
    """
**Logic Tensor Networks** unite neural networks with first-order fuzzy logic (**Real Logic**).
In one line: **predicate = network, rule = number, loss = 1 − SatAgg**.

- A **predicate** (e.g., `Smokes(x)` or `digit(x, d)`) is a neural network outputting a truth degree in `[0, 1]`.
- A **rule** (e.g., `forall x: Smokes(x) -> Cancer(x)`) is evaluated using differentiable **Stable Product** operators and generalized-mean quantifiers (`A'_pME`, `A'_pM`).
- **SatAgg** aggregates all KB facts and rules into a single satisfiability score in `[0, 1]`, and training minimizes `loss = 1 - SatAgg`.
- After training, **any formal query** can be evaluated and traced step-by-step to show every operator, sub-formula value, and linked KB fact or rule.
"""
)

st.warning(f"**Important note:** {TRACE_DISCLAIMER}")

st.subheader("Pages")
col1, col2 = st.columns(2)
with col1:
    st.markdown(
        """
- **Knowledge Base** (`1_Knowledge_Base`): All Smokers-Friends-Cancer facts and rules with satisfaction **before** and **after** training (`results/exp2/axiom_values.json`).
- **Query & Trace** (`2_Query_and_Trace`): Formal query input, interactive query builder, nested trace tree, Graphviz diagram, KB links, and plain-English walk-through.
- **Training & Results** (`3_Training_and_Results`): Experiment 1, Experiment 2, and Experiment 3 curves, tables, and paper comparisons.
"""
    )
with col2:
    st.markdown(
        """
- **Digit Addition** (`4_Digit_Addition`): Pick two offline MNIST test images, inspect CNN digit probabilities (`checkpoints/digit_cnn_best.pt`), and inspect guarded `exists d1, d2 [d1 + d2 = n]` pairs.
- **Refutation (E4)** (`5_Refutation_E4`): Compare Querying-After-Learning (Option 1) vs Reasoning-by-Refutation (Option 2) on `A | B |= A`.
"""
    )

st.page_link("pages/1_Knowledge_Base.py", label="Open Knowledge Base", icon="📚")
st.page_link("pages/2_Query_and_Trace.py", label="Open Query & Trace", icon="🔍")
st.page_link("pages/3_Training_and_Results.py", label="Open Training & Results", icon="📈")
st.page_link("pages/4_Digit_Addition.py", label="Open Digit Addition Demo", icon="🔢")
st.page_link("pages/5_Refutation_E4.py", label="Open Refutation (E4)", icon="⚖️")
