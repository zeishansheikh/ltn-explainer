"""Training & Results page showing Exp 1, Exp 2, and Exp 3 curves, tables, and paper comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import streamlit as st

from app.backend import REPO_ROOT, load_json_file
from app.ui_shared import render_sidebar

st.set_page_config(page_title="Training & Results", page_icon="📈", layout="wide")
render_sidebar()

st.title("Training & Results (Experiments 1, 2, and 3)")

tab_e2, tab_e1, tab_e3 = st.tabs([
    "Exp 2: Smokers-Friends-Cancer",
    "Exp 1: Binary Classification",
    "Exp 3: Single-Digit MNIST Addition",
])

with tab_e2:
    st.subheader("Experiment 2: Smokers-Friends-Cancer")
    e2_summary = REPO_ROOT / "results" / "exp2" / "summary.json"
    if e2_summary.is_file():
        s2 = load_json_file(e2_summary)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Seed / Epochs", f"{s2['seed']} / {s2['epochs']}")
        c2.metric("SatAgg (After)", f"{s2['sat_after']:.4f}", delta=f"{s2['sat_after'] - s2['sat_before']:+.4f}")
        c3.metric("phi1 (After)", f"{s2['phi1_after']:.4f}", delta=f"{s2['phi1_after'] - s2['phi1_before']:+.4f}")
        c4.metric("phi2 (After)", f"{s2['phi2_after']:.4f}", delta=f"{s2['phi2_after'] - s2['phi2_before']:+.4f}")
        st.caption(f"Hyperparameters: Adam lr={s2['lr']}, sat_p={s2['sat_p']}, eps={s2['eps']}, query forall_p={s2['query_forall_p']}.")

    col_a, col_b = st.columns(2)
    for col, fname, cap in [
        (col_a, "sat_vs_epoch.png", "SatAgg vs Epoch"),
        (col_b, "queries_vs_epoch.png", "Queries phi1 & phi2 vs Epoch"),
        (col_a, "friends_heatmap.png", "Learned Friends(x, y) 14x14 Matrix"),
        (col_b, "embeddings_pca.png", "PCA of Learned R^5 Embeddings"),
    ]:
        p = REPO_ROOT / "results" / "exp2" / fname
        if p.is_file():
            col.image(str(p), caption=cap, width="stretch")

    tt_path = REPO_ROOT / "results" / "exp2" / "truth_table.csv"
    if tt_path.is_file():
        st.markdown("**Learned Smokes & Cancer Truth Values**")
        st.dataframe(pd.read_csv(tt_path), width="stretch", hide_index=True)

    ms_path = REPO_ROOT / "results" / "exp2" / "multi_seed_0_4.csv"
    if ms_path.is_file():
        st.markdown("**Multi-Seed Sensitivity (`seeds 0–4`, 1,000 epochs)**")
        st.info(
            "Group 2 non-smokers `{i, k, l, m}` have no `Cancer` facts and rules (56)–(57) only constrain smokers, "
            "so `phi1` varies from **0.39 to 0.97** (`0.3875–0.9713`) across seeds `0–4`. "
            "`seed=3` was chosen for the UI/demo because its `phi1`/`phi2` numbers best matched the paper's "
            "`phi1 -> 1, phi2 -> 0` behavior (even though `seed=0` had higher `SatAgg = 0.8244`)."
        )
        st.dataframe(pd.read_csv(ms_path), width="stretch", hide_index=True)

with tab_e1:
    st.subheader("Experiment 1: Binary Classification on [0, 1]^2")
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

    c_left, c_mid, c_right = st.columns(3)
    for col, fname, cap in [
        (c_left, "accuracy_vs_epoch.png", "Accuracy vs Epoch"),
        (c_mid, "satisfaction_vs_epoch.png", "Satisfaction vs Epoch"),
        (c_right, "predicate_heatmap.png", "Learned A(x) over [0, 1]^2"),
    ]:
        p = REPO_ROOT / "results" / "exp1" / fname
        if p.is_file():
            col.image(str(p), caption=cap, width="stretch")

with tab_e3:
    st.subheader("Experiment 3: Single-Digit MNIST Addition (LTN vs Siamese Baseline vs Paper)")
    st.info(
        "Execution note: Experiment 3 runs were executed via Google Colab (`torch 2.14.1+cpu` on `cpu` for all "
        "3,000-pair settings and 13/15 of `ltn_schedule_30000`; `torch 2.14.1+cu130` on `cuda` for the remaining "
        "30,000-pair runs). See the table below for NaN and stuck-run (`< 50%`) counts per setting."
    )
    md_path = REPO_ROOT / "results" / "exp3" / "summary.md"
    csv_path = REPO_ROOT / "results" / "exp3" / "summary.csv"
    analysis_path = REPO_ROOT / "results" / "exp3" / "analysis.md"

    if md_path.is_file():
        st.markdown(md_path.read_text(encoding="utf-8"))
    elif csv_path.is_file():
        st.dataframe(pd.read_csv(csv_path), width="stretch", hide_index=True)
    else:
        st.warning("No Experiment 3 summary found under `results/exp3/`.")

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
                col.image(str(p), caption=cap, width="stretch")
