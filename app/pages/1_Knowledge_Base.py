"""Knowledge Base page (Smokers-Friends-Cancer, Experiment 2)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import streamlit as st

from app.backend import REPO_ROOT, TRACE_DISCLAIMER, load_json_file
from app.ui_shared import render_sidebar

st.set_page_config(page_title="Knowledge Base (Smokers)", page_icon="📚", layout="wide")
render_sidebar()

st.title("Knowledge Base — Smokers-Friends-Cancer (E2)")
st.caption(TRACE_DISCLAIMER)

axiom_path = REPO_ROOT / "results" / "exp2" / "axiom_values.json"
if not axiom_path.is_file():
    st.error(f"Missing `{axiom_path}`. Run `python experiments/exp2_smokers.py` first.")
    st.stop()

data = load_json_file(axiom_path)
axioms = data.get("axioms", [])

c1, c2, c3, c4 = st.columns(4)
c1.metric("SatAgg (Before)", f"{data['sat_before']:.4f}")
c2.metric("SatAgg (After)", f"{data['sat_after']:.4f}", delta=f"{data['sat_after'] - data['sat_before']:+.4f}")
c3.metric("phi1 (After, p=5)", f"{data['phi1_after']:.4f}", delta=f"{data['phi1_after'] - data['phi1_before']:+.4f}")
c4.metric("phi2 (After, p=5)", f"{data['phi2_after']:.4f}", delta=f"{data['phi2_after'] - data['phi2_before']:+.4f}")

tag_filter = st.radio("Filter axioms by tag", ["all", "fact", "rule"], horizontal=True)
rows = [a for a in axioms if tag_filter == "all" or a["tag"] == tag_filter]
df = pd.DataFrame(rows)
if not df.empty:
    df = df.rename(
        columns={
            "label": "Label",
            "text": "Formula",
            "tag": "Tag",
            "p": "Forall p",
            "before": "Before",
            "after": "After",
        }
    )
    df["Delta"] = df["After"] - df["Before"]
    st.write(f"Showing **{len(df)}** of {len(axioms)} KB axioms (seed={data.get('seed')}, epochs={data.get('epochs')}).")
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
        column_config={
            "Before": st.column_config.ProgressColumn("Before", min_value=0.0, max_value=1.0, format="%.4f"),
            "After": st.column_config.ProgressColumn("After", min_value=0.0, max_value=1.0, format="%.4f"),
            "Delta": st.column_config.NumberColumn("Delta", format="%+.4f"),
            "Forall p": st.column_config.NumberColumn("Forall p", format="%.1f"),
        },
    )
