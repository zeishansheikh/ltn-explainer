"""Unit tests for Experiment 4 refutation ELU penalty, continuity, differentiability, and decision rule."""

import math
import torch

from experiments.exp4_refutation import elu_soft_constraint, refutation_decision, _optimize_run


def test_elu_soft_constraint_values_and_continuity_at_q() -> None:
    """Verify exact values of elu(alpha, beta*(q - G(K))) and continuity at G(K) = q (SPEC Sec. 5, Eq. 24)."""
    q, alpha, beta = 0.95, 0.05, 10.0

    at_q = elu_soft_constraint(torch.tensor(q), q=q, alpha=alpha, beta=beta)
    assert math.isclose(float(at_q.item()), 0.0, abs_tol=1e-7)

    # Below q: linear beta * (q - g_k)
    below = elu_soft_constraint(torch.tensor(0.85), q=q, alpha=alpha, beta=beta)
    assert math.isclose(float(below.item()), 10.0 * 0.10, rel_tol=1e-6)

    # Above q: alpha * (exp(q - g_k) - 1)
    above = elu_soft_constraint(torch.tensor(1.00), q=q, alpha=alpha, beta=beta)
    expected_above = alpha * (math.exp(q - 1.00) - 1.0)
    assert math.isclose(float(above.item()), expected_above, rel_tol=1e-6)

    # Left and right limits at g_k -> q match 0.0
    eps = 1e-5
    left_lim = elu_soft_constraint(torch.tensor(q - eps), q=q, alpha=alpha, beta=beta)
    right_lim = elu_soft_constraint(torch.tensor(q + eps), q=q, alpha=alpha, beta=beta)
    assert abs(float(left_lim.item())) < 1e-3
    assert abs(float(right_lim.item())) < 1e-5
    assert abs(float(left_lim.item()) - float(right_lim.item())) < 1e-3


def test_elu_soft_constraint_differentiable_everywhere() -> None:
    """Verify finite, non-NaN gradients below, at, and above q."""
    q, alpha, beta = 0.95, 0.05, 10.0
    for val, expected_grad in [(0.50, -beta), (0.95, -beta), (1.00, -alpha * math.exp(q - 1.00))]:
        gk = torch.tensor(val, requires_grad=True)
        out = elu_soft_constraint(gk, q=q, alpha=alpha, beta=beta)
        out.backward()
        assert gk.grad is not None
        assert torch.isfinite(gk.grad)
        assert math.isclose(float(gk.grad.item()), expected_grad, rel_tol=1e-5)


def test_refutation_decision_three_cases() -> None:
    """Verify all three decision outcomes from SPEC Sec. 5 / Paper Eq. (23)."""
    c1 = refutation_decision(g_k=0.80, g_phi=0.10, q=0.95)
    assert c1["status"] == "consequence_holds" and c1["entailed"] is True

    c2 = refutation_decision(g_k=1.00, g_phi=0.99, q=0.95)
    assert c2["status"] == "assumed_to_hold" and c2["entailed"] is True

    c3 = refutation_decision(g_k=1.00, g_phi=0.00, q=0.95)
    assert c3["status"] == "refuted" and c3["entailed"] is False


def test_exp4_option1_misses_and_option2_refutes() -> None:
    """Verify Option 1 converges to (1, 1) and Option 2 finds counterexample (0, 1)."""
    r1 = _optimize_run("query_after_learning", epochs=5000, lr=0.001, q=0.95, alpha=0.05, beta=10.0, seed=0)
    assert r1["final"]["a"] > 0.99 and r1["final"]["b"] > 0.99
    assert r1["final"]["g_k"] >= 0.95 and r1["final"]["g_phi"] >= 0.95

    r2 = _optimize_run("refutation", epochs=5000, lr=0.001, q=0.95, alpha=0.05, beta=10.0, seed=0)
    assert r2["final"]["a"] < 0.01 and r2["final"]["b"] > 0.99
    assert r2["final"]["g_k"] >= 0.95 and r2["final"]["g_phi"] < 0.95
