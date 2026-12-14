"""Smoke tests for the Streamlit LTN UI backend and checkpoint loading (CPU, offline, weights_only=True)."""

from __future__ import annotations

import math
from pathlib import Path

from app.backend import (
    evaluate_digit_addition_pair,
    load_digit_cnn,
    load_mnist_test_offline,
    load_smokers_artifacts,
    run_smokers_query,
    trace_to_graphviz,
    trace_to_html,
)


def test_smokers_queries_trace_smoke() -> None:
    """Run 5 diverse Smokers KB queries without Streamlit running and check trace, HTML, DOT, and verdicts."""
    _model, kb, _meta = load_smokers_artifacts()

    queries = [
        ("Smokes(a)", "TRUE"),                                      # fact
        ("forall x: Smokes(x) -> Cancer(x)", None),                 # quantified rule (softened by f, g)
        ("forall p: Cancer(p) -> Smokes(p)", "TRUE"),               # phi1 (p=5)
        ("forall x: exists y: Friends(x, y)", None),                # nested quantifier (0.2817 at forall_p=5)
        ("Cancer(b)", "FALSE"),                                     # false statement
    ]

    for formula_str, expected_verdict in queries:
        res = run_smokers_query(kb, formula_str, forall_p=5.0, exists_p=6.0, q=0.75)
        assert res["value"] is not None and math.isfinite(res["value"])
        assert 0.0 <= res["value"] <= 1.0
        assert len(res["trace"]) >= 1
        assert res["walkthrough"]
        html_str = trace_to_html(res["trace"])
        assert "<details" in html_str and "</details>" in html_str
        dot_str = trace_to_graphviz(res["trace"])
        assert dot_str.startswith("digraph Trace {")
        if expected_verdict is not None:
            assert res["verdict"] == expected_verdict, f"{formula_str} gave {res['verdict']} ({res['value']})"


def test_digit_addition_demo_offline_smoke() -> None:
    """Verify DigitCNN loads with weights_only=True and evaluates an offline MNIST test pair."""
    model, meta = load_digit_cnn()
    assert meta["setting"] == "ltn_schedule_3000"
    imgs, labels = load_mnist_test_offline()
    target_n = int(labels[0].item() + labels[1].item())
    out = evaluate_digit_addition_pair(model, imgs[0], imgs[1], target_sum=target_n, p_exists=6.0)
    assert 0.0 <= out["exists_truth"] <= 1.0
    assert len(out["probs_x"]) == 10 and len(out["probs_y"]) == 10
    assert out["best_pair"] is not None
    assert out["best_pair"]["d1"] + out["best_pair"]["d2"] == target_n


def test_streamlit_pages_load_via_apptest() -> None:
    """Load every Streamlit page via AppTest without exceptions."""
    from streamlit.testing.v1 import AppTest

    repo_root = Path(__file__).resolve().parent.parent
    pages = [
        "app/app.py",
        "app/pages/1_Knowledge_Base.py",
        "app/pages/2_Query_and_Trace.py",
        "app/pages/3_Training_and_Results.py",
        "app/pages/4_Digit_Addition.py",
        "app/pages/5_Refutation_E4.py",
    ]
    for page in pages:
        at = AppTest.from_file(str(repo_root / page), default_timeout=20)
        at.run()
        assert not at.exception, f"{page} raised exceptions: {at.exception}"

