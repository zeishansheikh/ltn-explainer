"""Digit Addition Demo page (Experiment 3, offline MNIST + checkpoints/digit_cnn_best.pt)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt
import pandas as pd
import streamlit as st

from app.backend import evaluate_digit_addition_pair
from app.ui_shared import (
    get_digit_cnn_resource,
    get_mnist_test_resource,
    render_disclaimer_banner,
    render_page_header,
    render_sidebar,
)

st.set_page_config(page_title="Digit Addition Demo", page_icon="🔢", layout="wide")
render_sidebar()

render_page_header(
    "Single-Digit Addition Demo (Guarded Exists, E3)",
    "Pick two MNIST test images and inspect CNN digit probabilities plus the guarded existential sum evaluation.",
    badge="Experiment 3 · Weakly Supervised Neuro-Symbolic Addition",
)
render_disclaimer_banner(
    "Note: DigitCNN was trained on 3,000 image pairs using only sum labels d1 + d2 = n (zero digit labels during training)."
)

try:
    model, ckpt_meta = get_digit_cnn_resource()
    test_imgs, test_labels = get_mnist_test_resource()
except FileNotFoundError as exc:
    st.error(
        f"{exc}\n\nTo populate `checkpoints/digit_cnn_best.pt`, follow `kaggle/README_KAGGLE.md` "
        "to generate Exp 3 checkpoints and run `python experiments/aggregate_exp3.py`."
    )
    st.stop()

fin_meta = ckpt_meta.get("final", {})
add_acc = fin_meta.get("test_add_acc")
dig_acc = fin_meta.get("test_digit_acc")
add_acc_s = f"{add_acc*100:.2f}%" if isinstance(add_acc, (int, float)) else "N/A"
dig_acc_s = f"{dig_acc*100:.2f}%" if isinstance(dig_acc, (int, float)) else "N/A"
st.caption(
    f"Loaded `checkpoints/digit_cnn_best.pt` (`weights_only=True`, CPU) · Setting: `{ckpt_meta.get('setting')}` "
    f"(seed={ckpt_meta.get('seed')}) · Test Add Acc: **{add_acc_s}** · Test Digit Acc: **{dig_acc_s}**"
)

n_test = int(test_imgs.shape[0])
if "idx_x" not in st.session_state:
    st.session_state["idx_x"] = 3
if "idx_y" not in st.session_state:
    st.session_state["idx_y"] = 2


def _randomize_pair() -> None:
    st.session_state["idx_x"] = random.randint(0, n_test - 1)
    st.session_state["idx_y"] = random.randint(0, n_test - 1)


with st.container(border=True):
    ctrl_top1, ctrl_top2, ctrl_top3 = st.columns([2, 2, 1])
    idx_x = ctrl_top1.slider("MNIST test image x index", 0, n_test - 1, key="idx_x")
    idx_y = ctrl_top2.slider("MNIST test image y index", 0, n_test - 1, key="idx_y")
    ctrl_top3.write("")
    ctrl_top3.button("Random pair", width="stretch", type="primary", on_click=_randomize_pair)

img_x = test_imgs[idx_x]
img_y = test_imgs[idx_y]
true_dx = int(test_labels[idx_x].item())
true_dy = int(test_labels[idx_y].item())

preview = evaluate_digit_addition_pair(model, img_x, img_y, target_sum=true_dx + true_dy, p_exists=6.0)


def _digit_prob_chart(probs: list[float], pred_digit: int, title: str) -> alt.Chart:
    df_p = pd.DataFrame({
        "digit": [str(d) for d in range(10)],
        "prob": probs,
        "highlight": ["predicted" if d == pred_digit else "other" for d in range(10)],
    })
    return (
        alt.Chart(df_p)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("digit:N", title="Digit d", sort=[str(d) for d in range(10)]),
            y=alt.Y("prob:Q", title=title, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "highlight:N",
                legend=None,
                scale=alt.Scale(domain=["predicted", "other"], range=["#2563EB", "#CBD5E1"]),
            ),
            tooltip=["digit:N", alt.Tooltip("prob:Q", title="Prob", format=".4f")],
        )
        .properties(height=190)
    )


c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        h1, h2 = st.columns([1, 2.2])
        with h1:
            st.image(img_x.squeeze(0).numpy(), width=120, clamp=True)
        with h2:
            st.markdown(f"#### Image `x` (index `{idx_x}`)")
            st.markdown(
                f"True label: <span class='ltn-pill ltn-pill-neutral'>{true_dx}</span> &nbsp; "
                f"CNN argmax: <span class='ltn-pill ltn-pill-true'>{preview['pred_d1']}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Top confidence `digit(x, {preview['pred_d1']}) = {preview['probs_x'][preview['pred_d1']]:.4f}`")
        st.altair_chart(_digit_prob_chart(preview["probs_x"], preview["pred_d1"], "digit(x, d)"), width="stretch")

with c2:
    with st.container(border=True):
        h1, h2 = st.columns([1, 2.2])
        with h1:
            st.image(img_y.squeeze(0).numpy(), width=120, clamp=True)
        with h2:
            st.markdown(f"#### Image `y` (index `{idx_y}`)")
            st.markdown(
                f"True label: <span class='ltn-pill ltn-pill-neutral'>{true_dy}</span> &nbsp; "
                f"CNN argmax: <span class='ltn-pill ltn-pill-true'>{preview['pred_d2']}</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Top confidence `digit(y, {preview['pred_d2']}) = {preview['probs_y'][preview['pred_d2']]:.4f}`")
        st.altair_chart(_digit_prob_chart(preview["probs_y"], preview["pred_d2"], "digit(y, d)"), width="stretch")

with st.container(border=True):
    st.markdown("#### Guarded Existential Evaluation")
    st.code("exists d1, d2 [d1 + d2 = n]: digit(x, d1) & digit(y, d2)", language="text")

    s_col1, s_col2 = st.columns(2)
    target_n = s_col1.number_input(
        "Target sum n (0..18)",
        min_value=0,
        max_value=18,
        value=int(preview["pred_d1"] + preview["pred_d2"]),
        step=1,
    )
    p_exists = s_col2.slider("Exists exponent p (schedule runs 1 -> 6)", 1.0, 10.0, 6.0, 0.5)

    res = evaluate_digit_addition_pair(model, img_x, img_y, target_sum=int(target_n), p_exists=float(p_exists))

    m1, m2, m3 = st.columns(3)
    m1.metric("Truth that x + y = n", f"{res['exists_truth']:.4f}")
    best_pair = res["best_pair"]
    m2.metric(
        "Most contributing (d1, d2)",
        f"({best_pair['d1']}, {best_pair['d2']})" if best_pair else "None",
        delta=f"T'_P={best_pair['T\'_P(x, y)']:.4f}" if best_pair else None,
    )
    m3.metric("Valid pairs kept by guard", f"{len(res['valid_pairs'])} / 100")

    if res["valid_pairs"]:
        df_pairs = pd.DataFrame(res["valid_pairs"])
        df_pairs["pair"] = df_pairs.apply(lambda r: f"({int(r['d1'])}, {int(r['d2'])})", axis=1)

        t_col, c_col = st.columns([1.2, 1.0])
        with t_col:
            def _highlight_top(row: pd.Series) -> list[str]:
                if best_pair and row["d1"] == best_pair["d1"] and row["d2"] == best_pair["d2"]:
                    return ["background-color: #ECFDF5; color: #065F46; font-weight: bold"] * len(row)
                return [""] * len(row)

            st.dataframe(
                df_pairs[["d1", "d2", "digit(x, d1)", "digit(y, d2)", "T'_P(x, y)"]]
                .style.apply(_highlight_top, axis=1)
                .format({
                    "digit(x, d1)": "{:.4f}",
                    "digit(y, d2)": "{:.4f}",
                    "T'_P(x, y)": "{:.4f}",
                }),
                width="stretch",
                hide_index=True,
            )
        with c_col:
            pair_chart = (
                alt.Chart(df_pairs)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#2563EB")
                .encode(
                    y=alt.Y("pair:N", title="(d1, d2)", sort="-x"),
                    x=alt.X("T'_P(x, y):Q", title="Conjunction T'_P(x, y)", scale=alt.Scale(domain=[0, 1])),
                    tooltip=[
                        "pair:N",
                        alt.Tooltip("digit(x, d1):Q", format=".4f"),
                        alt.Tooltip("digit(y, d2):Q", format=".4f"),
                        alt.Tooltip("T'_P(x, y):Q", format=".4f"),
                    ],
                )
                .properties(height=280, title="Valid Pair Contributions")
            )
            st.altair_chart(pair_chart, width="stretch")

        st.caption(
            f"Sorted by conjunction `T'_P(digit(x, d1), digit(y, d2))`. "
            f"All {100 - len(res['valid_pairs'])} invalid pairs with `d1 + d2 != {target_n}` are masked out by the symbolic guard."
        )
