"""Knowledge Base page (Smokers-Friends-Cancer, Experiment 2)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.backend import REPO_ROOT, load_json_file
from app.ui_shared import render_disclaimer_banner, render_page_header, render_sidebar

st.set_page_config(page_title="Knowledge Base (Smokers)", page_icon="📚", layout="wide")
render_sidebar()

render_page_header(
    "Knowledge Base — Smokers-Friends-Cancer (E2)",
    "Inspect all KB facts and rules before and after training, plus learned truth values across people a–n.",
    badge="Experiment 2 · Semi-Supervised Grounding",
)
render_disclaimer_banner()

axiom_path = REPO_ROOT / "results" / "exp2" / "axiom_values.json"
if not axiom_path.is_file():
    st.error(f"Missing `{axiom_path}`. Run `python experiments/exp2_smokers.py` first.")
    st.stop()

data = load_json_file(axiom_path)
axioms = data.get("axioms", [])

# ---- Top KPIs ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("SatAgg (Before)", f"{data['sat_before']:.4f}")
c2.metric(
    "SatAgg (After)",
    f"{data['sat_after']:.4f}",
    delta=f"{data['sat_after'] - data['sat_before']:+.4f}",
)
c3.metric(
    "phi1 · Cancer -> Smokes",
    f"{data['phi1_after']:.4f}",
    delta=f"{data['phi1_after'] - data['phi1_before']:+.4f}",
)
c4.metric(
    "phi2 · Cancer -> Friends",
    f"{data['phi2_after']:.4f}",
    delta=f"{data['phi2_after'] - data['phi2_before']:+.4f}",
)

st.write("")

tab_rules, tab_people, tab_all = st.tabs([
    "Logical Rules (52)–(57)",
    "People & Friendship Matrix",
    f"All KB Axioms ({len(axioms)})",
])

with tab_rules:
    rule_rows = [a for a in axioms if a.get("tag") == "rule"]
    st.markdown(
        "Universally and existentially quantified axioms governing `Smokes(x)`, `Cancer(x)`, and `Friends(x, y)`. "
        "Note how rule **(56)** (`Smokes -> Cancer`) softens slightly because constants `f` and `g` are given smokers without cancer."
    )
    if rule_rows:
        df_rules = pd.DataFrame(rule_rows).rename(
            columns={
                "label": "Eq.",
                "text": "Formula",
                "tag": "Tag",
                "p": "p",
                "before": "Before",
                "after": "After",
            }
        )
        df_rules["Delta"] = df_rules["After"] - df_rules["Before"]
        st.dataframe(
            df_rules[["Eq.", "Formula", "p", "Before", "After", "Delta"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Eq.": st.column_config.TextColumn(width="small"),
                "Formula": st.column_config.TextColumn(width="large"),
                "p": st.column_config.NumberColumn("Forall p", format="%.1f", width="small"),
                "Before": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.4f"),
                "After": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.4f"),
                "Delta": st.column_config.NumberColumn(format="%+.4f", width="small"),
            },
        )

with tab_people:
    tt_path = REPO_ROOT / "results" / "exp2" / "truth_table.csv"
    fm_path = REPO_ROOT / "results" / "exp2" / "friends_matrix.csv"
    col_left, col_right = st.columns([1.05, 1.15])

    with col_left:
        with st.container(border=True):
            st.markdown("#### Learned Person Truths (`a..n`)")
            st.caption("Group `X1` (`a..h`) has complete Smokes & Cancer facts; Group `X2` (`i..n`) has no Cancer facts (`Cancer` is inferred).")
            if tt_path.is_file():
                df_tt = pd.read_csv(tt_path)
                st.dataframe(
                    df_tt,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "person": st.column_config.TextColumn("Person", width="small"),
                        "group": st.column_config.TextColumn("Group", width="small"),
                        "given_smokes": st.column_config.NumberColumn("Given Smokes", format="%.0f"),
                        "learned_smokes": st.column_config.ProgressColumn("Learned Smokes", min_value=0.0, max_value=1.0, format="%.3f"),
                        "given_cancer": st.column_config.NumberColumn("Given Cancer", format="%.0f"),
                        "learned_cancer": st.column_config.ProgressColumn("Learned Cancer", min_value=0.0, max_value=1.0, format="%.3f"),
                    },
                )
            else:
                st.info("`results/exp2/truth_table.csv` not found.")

    with col_right:
        with st.container(border=True):
            st.markdown("#### Learned `Friends(x, y)` Matrix (14×14)")
            st.caption("Symmetry `(53)` and anti-reflexivity `(52)` reflected across embeddings `a..n`.")
            if fm_path.is_file():
                df_fm = pd.read_csv(fm_path)
                df_long = df_fm.melt(id_vars="person", var_name="y", value_name="prob").rename(columns={"person": "x"})
                heatmap = (
                    alt.Chart(df_long)
                    .mark_rect(cornerRadius=2)
                    .encode(
                        x=alt.X("y:N", title="Person y", sort=list("abcdefghijklmn")),
                        y=alt.Y("x:N", title="Person x", sort=list("abcdefghijklmn")),
                        color=alt.Color(
                            "prob:Q",
                            title="Friends(x,y)",
                            scale=alt.Scale(scheme="blues", domain=[0, 1]),
                        ),
                        tooltip=[
                            alt.Tooltip("x:N", title="x"),
                            alt.Tooltip("y:N", title="y"),
                            alt.Tooltip("prob:Q", title="Truth", format=".4f"),
                        ],
                    )
                    .properties(height=420)
                )
                st.altair_chart(heatmap, width="stretch")
            else:
                st.info("`results/exp2/friends_matrix.csv` not found.")

with tab_all:
    fc1, fc2, fc3 = st.columns([1.1, 1.4, 1.1])
    tag_filter = fc1.radio("Axiom type", ["all", "fact", "rule"], horizontal=True)
    search_text = fc2.text_input("Search formula or equation", placeholder="e.g. Friends(a, b) or (56)")
    delta_filter = fc3.selectbox("Change filter", ["all", "improved (delta > 0)", "softened (delta < 0)"])

    df_all = pd.DataFrame(axioms)
    if not df_all.empty:
        df_all = df_all.rename(
            columns={
                "label": "Label",
                "text": "Formula",
                "tag": "Tag",
                "p": "Forall p",
                "before": "Before",
                "after": "After",
            }
        )
        df_all["Delta"] = df_all["After"] - df_all["Before"]

        if tag_filter != "all":
            df_all = df_all[df_all["Tag"] == tag_filter]
        if search_text.strip():
            q_s = search_text.strip().lower()
            df_all = df_all[
                df_all["Formula"].str.lower().str.contains(q_s, na=False)
                | df_all["Label"].str.lower().str.contains(q_s, na=False)
            ]
        if delta_filter == "improved (delta > 0)":
            df_all = df_all[df_all["Delta"] > 0]
        elif delta_filter == "softened (delta < 0)":
            df_all = df_all[df_all["Delta"] < 0]

        st.caption(
            f"Showing **{len(df_all)}** of **{len(axioms)}** KB axioms "
            f"(seed={data.get('seed')}, epochs={data.get('epochs')})."
        )
        st.dataframe(
            df_all[["Label", "Tag", "Formula", "Forall p", "Before", "After", "Delta"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Label": st.column_config.TextColumn(width="small"),
                "Tag": st.column_config.TextColumn(width="small"),
                "Formula": st.column_config.TextColumn(width="large"),
                "Forall p": st.column_config.NumberColumn(format="%.1f", width="small"),
                "Before": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.4f"),
                "After": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.4f"),
                "Delta": st.column_config.NumberColumn(format="%+.4f", width="small"),
            },
        )
