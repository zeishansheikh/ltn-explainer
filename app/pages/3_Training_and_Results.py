"""Training & Results page showing Exp 1, Exp 2, and Exp 3 curves, tables, and paper comparisons."""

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

st.set_page_config(page_title="Training & Results", page_icon="📈", layout="wide")
render_sidebar()

render_page_header(
    "Training & Results — Experiments 1, 2, and 3",
    "Explore satisfiability trajectories, accuracy metrics, multi-seed variance, and paper benchmarks.",
    badge="Experimental Evaluation",
)
render_disclaimer_banner()

tab_e2, tab_e1, tab_e3 = st.tabs([
    "Exp 2 · Smokers-Friends-Cancer",
    "Exp 1 · Binary Classification",
    "Exp 3 · Single-Digit MNIST Addition",
])

with tab_e2:
    e2_summary = REPO_ROOT / "results" / "exp2" / "summary.json"
    if e2_summary.is_file():
        s2 = load_json_file(e2_summary)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Seed / Epochs", f"{s2['seed']} / {s2['epochs']}")
        c2.metric("SatAgg (After)", f"{s2['sat_after']:.4f}", delta=f"{s2['sat_after'] - s2['sat_before']:+.4f}")
        c3.metric("phi1 (After)", f"{s2['phi1_after']:.4f}", delta=f"{s2['phi1_after'] - s2['phi1_before']:+.4f}")
        c4.metric("phi2 (After)", f"{s2['phi2_after']:.4f}", delta=f"{s2['phi2_after'] - s2['phi2_before']:+.4f}")
        st.caption(
            f"Hyperparameters: Adam lr={s2['lr']}, sat_p={s2['sat_p']}, eps={s2['eps']}, "
            f"query forall_p={s2['query_forall_p']}."
        )

    h2_path = REPO_ROOT / "results" / "exp2" / "history.csv"
    if h2_path.is_file():
        with st.container(border=True):
            st.markdown("#### Interactive Training Trajectory (`SatAgg`, `phi1`, `phi2`)")
            df_h2 = pd.read_csv(h2_path)
            df_h2_long = df_h2.melt(
                id_vars=["epoch"],
                value_vars=["sat", "phi1", "phi2"],
                var_name="metric",
                value_name="value",
            )
            chart_e2 = (
                alt.Chart(df_h2_long)
                .mark_line(strokeWidth=2.4)
                .encode(
                    x=alt.X("epoch:Q", title="Epoch"),
                    y=alt.Y("value:Q", title="Truth / Satisfiability", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "metric:N",
                        title="Metric",
                        scale=alt.Scale(
                            domain=["sat", "phi1", "phi2"],
                            range=["#2563EB", "#059669", "#DC2626"],
                        ),
                    ),
                    tooltip=["epoch:Q", "metric:N", alt.Tooltip("value:Q", format=".4f")],
                )
                .properties(height=300)
            )
            st.altair_chart(chart_e2, width="stretch")

    col_a, col_b = st.columns(2)
    for col, fname, cap in [
        (col_a, "sat_vs_epoch.png", "SatAgg vs Epoch"),
        (col_b, "queries_vs_epoch.png", "Queries phi1 & phi2 vs Epoch"),
        (col_a, "friends_heatmap.png", "Learned Friends(x, y) 14x14 Matrix"),
        (col_b, "embeddings_pca.png", "PCA of Learned R^5 Embeddings"),
    ]:
        p = REPO_ROOT / "results" / "exp2" / fname
        if p.is_file():
            with col.container(border=True):
                st.image(str(p), caption=cap, width="stretch")

    tt_path = REPO_ROOT / "results" / "exp2" / "truth_table.csv"
    if tt_path.is_file():
        with st.container(border=True):
            st.markdown("#### Learned Smokes & Cancer Truth Values")
            st.dataframe(
                pd.read_csv(tt_path),
                width="stretch",
                hide_index=True,
                column_config={
                    "learned_smokes": st.column_config.ProgressColumn("Learned Smokes", min_value=0.0, max_value=1.0, format="%.4f"),
                    "learned_cancer": st.column_config.ProgressColumn("Learned Cancer", min_value=0.0, max_value=1.0, format="%.4f"),
                },
            )

    ms_path = REPO_ROOT / "results" / "exp2" / "multi_seed_0_4.csv"
    if ms_path.is_file():
        with st.container(border=True):
            st.markdown("#### Multi-Seed Sensitivity (`seeds 0–4`, 1,000 epochs)")
            st.info(
                "Group 2 non-smokers `{i, k, l, m}` have no `Cancer` facts and rules (56)–(57) only constrain smokers, "
                "so `phi1` varies from **0.39 to 0.97** (`0.3875–0.9713`) across seeds `0–4`. "
                "`seed=3` was chosen for the UI/demo because its `phi1`/`phi2` numbers best matched the paper's "
                "`phi1 -> 1, phi2 -> 0` behavior (even though `seed=0` had higher `SatAgg = 0.8244`)."
            )
            st.dataframe(pd.read_csv(ms_path), width="stretch", hide_index=True)

with tab_e1:
    e1_summary = REPO_ROOT / "results" / "exp1" / "summary.json"
    if e1_summary.is_file():
        s1 = load_json_file(e1_summary)
        fin = s1["final"]
        cfg = s1["config"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Runs / Points", f"{cfg['runs']} / {cfg['n_points']}")
        c2.metric("Test Acc (mean ± std)", f"{fin['test_acc_mean']*100:.2f}% ± {fin['test_acc_std']*100:.2f}%")
        c3.metric("Train Sat (mean)", f"{fin['train_sat_mean']:.4f}")
        c4.metric("Test Sat (mean)", f"{fin['test_sat_mean']:.4f}")

    h1_path = REPO_ROOT / "results" / "exp1" / "history.csv"
    if h1_path.is_file():
        with st.container(border=True):
            st.markdown("#### Interactive Mean Accuracy & Satisfaction Curves (10 seeds)")
            df_h1 = pd.read_csv(h1_path)
            df_h1_long = df_h1.melt(
                id_vars=["epoch"],
                value_vars=["train_acc_mean", "test_acc_mean", "train_sat_mean", "test_sat_mean"],
                var_name="metric",
                value_name="value",
            )
            chart_e1 = (
                alt.Chart(df_h1_long)
                .mark_line(strokeWidth=2.2)
                .encode(
                    x=alt.X("epoch:Q", title="Epoch"),
                    y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0.4, 1.02])),
                    color=alt.Color(
                        "metric:N",
                        title="Metric",
                        scale=alt.Scale(
                            domain=["train_acc_mean", "test_acc_mean", "train_sat_mean", "test_sat_mean"],
                            range=["#1D4ED8", "#0EA5E9", "#059669", "#8B5CF6"],
                        ),
                    ),
                    tooltip=["epoch:Q", "metric:N", alt.Tooltip("value:Q", format=".4f")],
                )
                .properties(height=300)
            )
            st.altair_chart(chart_e1, width="stretch")

    c_left, c_mid, c_right = st.columns(3)
    for col, fname, cap in [
        (c_left, "accuracy_vs_epoch.png", "Accuracy vs Epoch"),
        (c_mid, "satisfaction_vs_epoch.png", "Satisfaction vs Epoch"),
        (c_right, "predicate_heatmap.png", "Learned A(x) over [0, 1]^2"),
    ]:
        p = REPO_ROOT / "results" / "exp1" / fname
        if p.is_file():
            with col.container(border=True):
                st.image(str(p), caption=cap, width="stretch")

with tab_e3:
    st.info(
        "Execution provenance: Experiment 3 runs were executed via Google Colab (`torch 2.14.1+cpu` on `cpu` for all "
        "3,000-pair settings and 13/15 of `ltn_schedule_30000`; `torch 2.14.1+cu130` on `cuda` for the remaining "
        "30,000-pair runs). See the table below for NaN and stuck-run (`< 50%`) counts per setting."
    )
    md_path = REPO_ROOT / "results" / "exp3" / "summary.md"
    csv_path = REPO_ROOT / "results" / "exp3" / "summary.csv"
    analysis_path = REPO_ROOT / "results" / "exp3" / "analysis.md"

    if csv_path.is_file():
        df_e3 = pd.read_csv(csv_path)

        # Interactive comparison chart for non-NaN settings
        df_plot = df_e3[df_e3["n_nan"] < df_e3["n_runs"]].copy()
        if not df_plot.empty:
            with st.container(border=True):
                st.markdown("#### Test Addition Accuracy (%) — All 15 Runs vs Best-10 [Train] vs Paper")
                df_bars = pd.DataFrame({
                    "Setting": df_plot["label"] + " (" + df_plot["n_pairs"].astype(str) + ")",
                    "n_pairs": df_plot["n_pairs"],
                    "All 15 Mean (%)": df_plot["all_add_mean"] * 100.0,
                    "Best-10 [Train] (%)": df_plot["b10_train_add_mean"] * 100.0,
                    "Paper Target (%)": df_plot["paper_pct"],
                })
                df_bars_long = df_bars.melt(
                    id_vars=["Setting", "n_pairs"],
                    value_vars=["All 15 Mean (%)", "Best-10 [Train] (%)", "Paper Target (%)"],
                    var_name="Benchmark",
                    value_name="Accuracy",
                ).dropna(subset=["Accuracy"])
                bar_e3 = (
                    alt.Chart(df_bars_long)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("Setting:N", title=None, axis=alt.Axis(labelAngle=-20)),
                        xOffset="Benchmark:N",
                        y=alt.Y("Accuracy:Q", title="Test Addition Accuracy (%)", scale=alt.Scale(domain=[0, 100])),
                        color=alt.Color(
                            "Benchmark:N",
                            scale=alt.Scale(
                                domain=["All 15 Mean (%)", "Best-10 [Train] (%)", "Paper Target (%)"],
                                range=["#2563EB", "#059669", "#F59E0B"],
                            ),
                        ),
                        tooltip=["Setting:N", "Benchmark:N", alt.Tooltip("Accuracy:Q", format=".2f")],
                    )
                    .properties(height=320)
                )
                st.altair_chart(bar_e3, width="stretch")

        with st.container(border=True):
            st.markdown("#### Aggregated Benchmark Table (9 Settings × 15 Seeds)")
            display_df = pd.DataFrame({
                "Setting": df_e3["setting"],
                "Pairs": df_e3["n_pairs"],
                "Method": df_e3["label"],
                "Devices": df_e3["devices"],
                "NaN": df_e3["n_nan"],
                "Stuck (<50%)": df_e3["n_stuck"],
                "All 15 Acc (%)": df_e3.apply(
                    lambda r: f"{r['all_add_mean']*100:.2f} ± {r['all_add_std']*100:.2f}", axis=1
                ),
                "Best-10 [Train] (%)": df_e3.apply(
                    lambda r: "N/A" if pd.isna(r["b10_train_add_mean"]) else f"{r['b10_train_add_mean']*100:.2f} ± {r['b10_train_add_std']*100:.2f}",
                    axis=1,
                ),
                "Paper (%)": df_e3["paper_pct"].apply(lambda v: "—" if pd.isna(v) else f"{v:.2f}"),
                "Digit Acc (%)": df_e3.apply(
                    lambda r: "—" if pd.isna(r["all_dig_mean"]) else f"{r['all_dig_mean']*100:.2f} ± {r['all_dig_std']*100:.2f}",
                    axis=1,
                ),
            })
            st.dataframe(display_df, width="stretch", hide_index=True)

    if md_path.is_file():
        with st.expander("Full Markdown Summary & Welch t-Tests (results/exp3/summary.md)", expanded=False):
            st.markdown(md_path.read_text(encoding="utf-8"))

    if analysis_path.is_file():
        with st.expander("Honest Analysis (results/exp3/analysis.md)", expanded=False):
            st.markdown(analysis_path.read_text(encoding="utf-8"))

    plots_dir = REPO_ROOT / "results" / "exp3" / "plots"
    plot_specs = [
        ("accuracy_vs_epoch.png", "Test Addition Accuracy vs Epoch (3,000 & 30,000 pairs)"),
        ("satisfaction_vs_epoch.png", "Training Satisfiability vs Epoch (schedule vs const1 vs const2)"),
        ("final_accuracy_bars.png", "Final Accuracy: All 15 vs Best-10 [Train] vs Paper"),
        ("stable_vs_nonstable_ablation.png", "Stable (eps=1e-4) vs Non-Stable (eps=0) Ablation"),
        ("stuck_runs.png", "Stuck Runs (< 50%) Across Settings & Constant p=2"),
    ]
    for i in range(0, len(plot_specs), 2):
        cols = st.columns(2)
        for col, (fname, cap) in zip(cols, plot_specs[i : i + 2]):
            p = plots_dir / fname
            if p.is_file():
                with col.container(border=True):
                    st.image(str(p), caption=cap, width="stretch")
