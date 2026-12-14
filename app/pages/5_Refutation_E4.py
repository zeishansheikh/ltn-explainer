"""Reasoning by Refutation (Experiment 4) page."""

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

st.set_page_config(page_title="Refutation (E4)", page_icon="⚖️", layout="wide")
render_sidebar()

st.title("Reasoning by Refutation — A | B |= A (Experiment 4)")

summary_path = REPO_ROOT / "results" / "exp4" / "summary.json"
if not summary_path.is_file():
    st.error(f"Missing `{summary_path}`. Run `python experiments/exp4_refutation.py` first.")
    st.stop()

data = load_json_file(summary_path)
hp = data["hyperparameters"]
opt1 = data["option1_query_after_learning"]
opt2 = data["option2_refutation"]

st.markdown(
    f"""
**Problem:** Given Knowledge Base `K = {{A | B}}` (`G(K) = a + b - ab`, `eps = 0`) and query `phi = A`,
does `K |=_q phi` hold at threshold `q = {hp['q']}`?
Truth: **NO** — `(a = 0, b = 1)` satisfies `G(K) = 1.0 >= {hp['q']}` while `G(A) = 0 < {hp['q']}`.
"""
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Option 1: Querying After Learning")
    st.markdown(
        "Minimizes `1 - G(K)` from `a = b = 0` (10 runs of Adam, 5,000 epochs). "
        "Because `dG(K)/da = 1 - b` and `dG(K)/db = 1 - a` are symmetric along `a = b`, "
        "every run walks straight to `(1, 1)` and **misses the counterexample**."
    )
    r0 = opt1["runs"][0]["final"]
    st.metric("Final (a, b)", f"({r0['a']:.4f}, {r0['b']:.4f})")
    st.metric("Decision", f"{opt1['decision']['status']} (G(phi)={r0['g_phi']:.4f})")
    st.warning(opt1["decision"]["reason"])

with c2:
    st.subheader("Option 2: Reasoning by Refutation")
    st.markdown(
        f"Minimizes `G(phi) + elu(alpha={hp['alpha']}, beta={hp['beta']} * (q - G(K)))`. "
        "First satisfies `G(K) >= q`, then drives `G(phi) = a -> 0` while holding `G(K) = 1.0`, "
        "converging to `(0, 1)` and **refuting** the consequence."
    )
    f2 = opt2["final"]
    st.metric("Final (a, b)", f"({f2['a']:.4f}, {f2['b']:.4f})")
    st.metric("Decision", f"{opt2['decision']['status']} (G(phi)={f2['g_phi']:.4f})")
    st.success(opt2["decision"]["reason"])

p_cols = st.columns(2)
p1 = REPO_ROOT / "results" / "exp4" / "loss_and_sat_vs_epoch.png"
p2 = REPO_ROOT / "results" / "exp4" / "trajectory_2d.png"
if p1.is_file():
    p_cols[0].image(str(p1), caption="Loss & Truth Values vs Epoch", width="stretch")
if p2.is_file():
    p_cols[1].image(str(p2), caption="2-D (a, b) Trajectories on G(K) = a + b - ab", width="stretch")

rand_path = REPO_ROOT / "results" / "exp4_random_init" / "summary.json"
if rand_path.is_file():
    with st.expander("Ablation: Random Initialization a, b ~ U(0, 1) (10 seeds)", expanded=False):
        rdata = load_json_file(rand_path)
        st.caption(
            "Under deterministic a=b=0 init, Option 1's 10 runs are identical repetitions. "
            "With random U(0, 1) init, Option 1 only finds partial counterexamples when b_init > a_init (3/10 seeds), "
            "whereas Option 2 converges to exact (0.0, 1.0) on all 10/10 seeds."
        )
        rows = []
        for r1, r2 in zip(rdata["option1_query_after_learning"]["runs"], rdata["option2_refutation"]["runs"]):
            rows.append({
                "seed": r1["seed"],
                "init (a, b)": f"({r1['init']['a']:.3f}, {r1['init']['b']:.3f})",
                "Opt 1 final (a, b)": f"({r1['final']['a']:.4f}, {r1['final']['b']:.4f})",
                "Opt 2 final (a, b)": f"({r2['final']['a']:.4f}, {r2['final']['b']:.4f})",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
