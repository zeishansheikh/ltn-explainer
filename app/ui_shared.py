"""Shared Streamlit cache wrappers and sidebar helpers for the LTN UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from app.backend import (
    REPO_ROOT,
    TRACE_DISCLAIMER,
    load_digit_cnn,
    load_mnist_test_offline,
    load_smokers_artifacts,
)
from experiments.exp2_smokers import SmokersModel
from experiments.exp3_digits import DigitCNN
from ltn_mini.knowledge_base import KnowledgeBase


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
    """Render shared project info, paper citation, and trace legend in the Streamlit sidebar."""
    with st.sidebar:
        st.markdown("### Logic Tensor Networks")
        st.caption(
            "PyTorch implementation of Badreddine et al., *Logic Tensor Networks*, "
            "Artificial Intelligence 303 (2022), arXiv:2012.13635."
        )
        st.info(TRACE_DISCLAIMER)
        with st.expander("How to read the trace", expanded=False):
            st.markdown(
                "- **Atom** (`Smokes(a)`): predicate output on embeddings; shows whether it matches a `[given]` KB fact or is `[learned]`.\n"
                "- **Connective** (`~`, `&`, `|`, `->`, `<->`): Stable Product fuzzy operator (`eps = 1e-4`).\n"
                "- **Quantifier** (`forall`, `exists`): generalized mean aggregation (`A'_pME`, `A'_pM`) with exponent `p`.\n"
                "- **Guard** (`[d1 + d2 = n]`): symbolic mask showing `kept / total` entries receiving gradient.\n"
                "- **KB links**: given facts and rules sharing the same predicate/constants."
            )
