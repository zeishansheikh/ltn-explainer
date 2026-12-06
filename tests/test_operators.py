"""Unit tests for Stable Product Real Logic operators (SPEC Sec. 2 and Sec. 8)."""

import pytest
import torch

from ltn_mini.operators import And, Iff, Implies, Not, Or, pi0, pi1


def test_projections() -> None:
    x = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(pi0(x, eps=0.0), x, atol=1e-6)
    assert torch.allclose(pi1(x, eps=0.0), x, atol=1e-6)
    p0 = pi0(x, eps=1e-4)
    p1 = pi1(x, eps=1e-4)
    assert torch.all(p0 > 0.0) and torch.all(p0 <= 1.0)
    assert torch.all(p1 >= 0.0) and torch.all(p1 < 1.0)


def test_spec_numeric_vectors_plain_product() -> None:
    assert torch.isclose(Not(torch.tensor(0.3)), torch.tensor(0.7), atol=1e-6)
    assert torch.isclose(
        And(torch.tensor(0.5), torch.tensor(0.4), eps=0.0),
        torch.tensor(0.2),
        atol=1e-6,
    )
    assert torch.isclose(
        Or(torch.tensor(0.5), torch.tensor(0.4), eps=0.0),
        torch.tensor(0.7),
        atol=1e-6,
    )
    assert torch.isclose(
        Implies(torch.tensor(0.9), torch.tensor(0.1), eps=0.0),
        torch.tensor(0.19),
        atol=1e-6,
    )
    assert torch.isclose(
        Implies(torch.tensor(0.9), torch.tensor(0.9), eps=0.0),
        torch.tensor(0.91),
        atol=1e-6,
    )


def test_implies_stable_product_tolerance() -> None:
    val = Implies(torch.tensor(0.9), torch.tensor(0.1), eps=1e-4)
    assert torch.isclose(val, torch.tensor(0.19), atol=1e-3)


def test_iff_and_broadcasting() -> None:
    a = torch.tensor([[0.9], [0.2]])  # shape (2, 1)
    b = torch.tensor([0.1, 0.8, 0.2])  # shape (3,)
    out_and = And(a, b, eps=0.0)
    out_iff = Iff(a, b, eps=0.0)
    assert out_and.shape == (2, 3)
    assert out_iff.shape == (2, 3)
    expected_iff = Implies(a, b, eps=0.0) * Implies(b, a, eps=0.0)
    assert torch.allclose(out_iff, expected_iff, atol=1e-6)


def test_edge_gradients_finite_with_eps() -> None:
    eps = 1e-4

    # And(0, 0)
    a = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    y = And(a, b, eps=eps)
    ga, gb = torch.autograd.grad(y, (a, b))
    assert torch.isfinite(ga) and torch.isfinite(gb)

    # Or(1, 1)
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    y = Or(a, b, eps=eps)
    ga, gb = torch.autograd.grad(y, (a, b))
    assert torch.isfinite(ga) and torch.isfinite(gb)
    assert ga.item() > 0.0 and gb.item() > 0.0

    # Implies(0, 1)
    a = torch.tensor(0.0, requires_grad=True)
    b = torch.tensor(1.0, requires_grad=True)
    y = Implies(a, b, eps=eps)
    ga, gb = torch.autograd.grad(y, (a, b))
    assert torch.isfinite(ga) and torch.isfinite(gb)
    assert ga.item() != 0.0 and gb.item() != 0.0


def test_and_vanishing_gradient_eps0_vs_stable() -> None:
    a0 = torch.tensor(0.0, requires_grad=True)
    b0 = torch.tensor(0.0, requires_grad=True)
    y0 = And(a0, b0, eps=0.0)
    ga0, gb0 = torch.autograd.grad(y0, (a0, b0))
    assert ga0.item() == 0.0
    assert gb0.item() == 0.0

    a1 = torch.tensor(0.0, requires_grad=True)
    b1 = torch.tensor(0.0, requires_grad=True)
    y1 = And(a1, b1, eps=1e-4)
    ga1, gb1 = torch.autograd.grad(y1, (a1, b1))
    assert ga1.item() > 0.0
    assert gb1.item() > 0.0
