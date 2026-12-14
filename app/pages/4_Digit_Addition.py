"""Digit Addition Demo page (Experiment 3, offline MNIST + checkpoints/digit_cnn_best.pt)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import streamlit as st

from app.backend import TRACE_DISCLAIMER, evaluate_digit_addition_pair
from app.ui_shared import get_digit_cnn_resource, get_mnist_test_resource, render_sidebar

st.set_page_config(page_title="Digit Addition Demo", page_icon="🔢", layout="wide")
render_sidebar()

st.title("Single-Digit Addition Demo (Guarded Exists, E3)")
st.info(
    f"{TRACE_DISCLAIMER} Note: `DigitCNN` was trained on 3,000 image pairs using **only sum labels** "
    "`d1 + d2 = n` (zero digit labels during training)."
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

st.caption(
    f"Loaded `checkpoints/digit_cnn_best.pt` (`weights_only=True`, CPU): "
    f"`{ckpt_meta.get('setting')}` seed={ckpt_meta.get('seed')} "
    f"(final test_add_acc={ckpt_meta.get('final', {}).get('test_add_acc', 'N/A')}, "
    f"test_digit_acc={ckpt_meta.get('final', {}).get('test_digit_acc', 'N/A')})."
)

n_test = int(test_imgs.shape[0])
if "idx_x" not in st.session_state:
    st.session_state["idx_x"] = 3
if "idx_y" not in st.session_state:
    st.session_state["idx_y"] = 2

ctrl_top1, ctrl_top2, ctrl_top3 = st.columns([2, 2, 1])
if ctrl_top3.button("Random pair"):
    st.session_state["idx_x"] = random.randint(0, n_test - 1)
    st.session_state["idx_y"] = random.randint(0, n_test - 1)

idx_x = ctrl_top1.slider("MNIST test image x index", 0, n_test - 1, key="idx_x")
idx_y = ctrl_top2.slider("MNIST test image y index", 0, n_test - 1, key="idx_y")

img_x = test_imgs[idx_x]
img_y = test_imgs[idx_y]
true_dx = int(test_labels[idx_x].item())
true_dy = int(test_labels[idx_y].item())

# Quick forward pass for default sum suggestion before evaluation
preview = evaluate_digit_addition_pair(model, img_x, img_y, target_sum=true_dx + true_dy, p_exists=6.0)

c1, c2 = st.columns(2)
with c1:
    st.markdown(f"**Image x** (index `{idx_x}`, true digit `{true_dx}`, CNN argmax `{preview['pred_d1']}`)")
    st.image(img_x.squeeze(0).numpy(), width=140, clamp=True)
    st.bar_chart(pd.DataFrame({"prob": preview["probs_x"]}, index=[str(d) for d in range(10)]))
with c2:
    st.markdown(f"**Image y** (index `{idx_y}`, true digit `{true_dy}`, CNN argmax `{preview['pred_d2']}`)")
    st.image(img_y.squeeze(0).numpy(), width=140, clamp=True)
    st.bar_chart(pd.DataFrame({"prob": preview["probs_y"]}, index=[str(d) for d in range(10)]))

st.subheader("Guarded Existential Evaluation")
st.code("exists d1, d2 [d1 + d2 = n]: digit(x, d1) & digit(y, d2)", language="text")

s_col1, s_col2 = st.columns(2)
target_n = s_col1.number_input("Target sum n (0..18)", min_value=0, max_value=18, value=int(preview["pred_d1"] + preview["pred_d2"]), step=1)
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

    def _highlight_top(row: pd.Series) -> list[str]:
        if best_pair and row["d1"] == best_pair["d1"] and row["d2"] == best_pair["d2"]:
            return ["background-color: #dcfce7; font-weight: bold"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df_pairs.style.apply(_highlight_top, axis=1).format({
            "digit(x, d1)": "{:.4f}",
            "digit(y, d2)": "{:.4f}",
            "T'_P(x, y)": "{:.4f}",
        }),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Sorted by conjunction `T'_P(digit(x, d1), digit(y, d2))`. "
        f"All {100 - len(res['valid_pairs'])} invalid pairs with `d1 + d2 != {target_n}` are masked out by the symbolic guard."
    )
