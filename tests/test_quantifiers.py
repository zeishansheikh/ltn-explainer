"""Unit tests for LTN quantifiers, guarded quantifiers, and SatAgg (SPEC Sec. 2, 3, 4, 8)."""

import math
import torch

from ltn_mini.operators import Implies
from ltn_mini.quantifiers import exists, exists_masked, forall, forall_masked
from ltn_mini.sat import sat_agg, sat_loss


def test_spec_quantifier_numeric_vectors() -> None:
    x = torch.tensor([0.2, 0.7, 0.8])
    expected_mean = (0.2 + 0.7 + 0.8) / 3.0
    assert torch.isclose(forall(x, dim=0, p=1, eps=0.0), torch.tensor(expected_mean), atol=1e-6)
    assert torch.isclose(exists(x, dim=0, p=1, eps=0.0), torch.tensor(expected_mean), atol=1e-6)

    x01 = torch.tensor([0.0, 1.0])
    assert torch.isclose(
        forall(x01, dim=0, p=2, eps=0.0),
        torch.tensor(1.0 - math.sqrt(0.5)),
        atol=1e-6,
    )
    assert torch.isclose(
        exists(x01, dim=0, p=2, eps=0.0),
        torch.tensor(math.sqrt(0.5)),
        atol=1e-6,
    )

    x11 = torch.tensor([1.0, 1.0])
    assert torch.isclose(forall(x11, dim=0, p=2, eps=0.0), torch.tensor(1.0), atol=1e-6)


def test_guarded_vs_implication_example() -> None:
    m = torch.tensor([0.0, 1.0, 1.0])
    phi = torch.tensor([0.2, 0.7, 0.8])

    impl_val = forall(Implies(m, phi, eps=0.0), dim=0, p=1, eps=0.0)
    guarded_val = forall_masked(phi, m.bool(), dim=0, p=1, eps=0.0)

    assert torch.isclose(impl_val, torch.tensor((1.0 + 0.7 + 0.8) / 3.0), atol=1e-6)
    assert torch.isclose(guarded_val, torch.tensor(0.75), atol=1e-6)
    assert not torch.isclose(impl_val, guarded_val, atol=1e-3)


def test_empty_mask_semantics_and_gradients() -> None:
    x = torch.tensor([0.2, 0.7, 0.8], requires_grad=True)
    empty = torch.tensor([False, False, False])

    f_empty = forall_masked(x, empty, dim=0, p=2, eps=1e-4)
    e_empty = exists_masked(x, empty, dim=0, p=2, eps=1e-4)
    assert torch.isclose(f_empty, torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(e_empty, torch.tensor(0.0), atol=1e-6)

    gf = torch.autograd.grad(f_empty, x, retain_graph=True)[0]
    ge = torch.autograd.grad(e_empty, x)[0]
    assert torch.all(gf == 0.0)
    assert torch.all(ge == 0.0)


def test_masked_out_entries_receive_zero_gradient() -> None:
    x = torch.tensor([0.2, 0.7, 0.8], requires_grad=True)
    mask = torch.tensor([False, True, True])

    out_f = forall_masked(x, mask, dim=0, p=2, eps=1e-4)
    grad_f = torch.autograd.grad(out_f, x, retain_graph=True)[0]
    assert grad_f[0].item() == 0.0
    assert torch.all(torch.isfinite(grad_f))
    assert grad_f[1].item() != 0.0 and grad_f[2].item() != 0.0

    out_e = exists_masked(x, mask, dim=0, p=2, eps=1e-4)
    grad_e = torch.autograd.grad(out_e, x)[0]
    assert grad_e[0].item() == 0.0
    assert torch.all(torch.isfinite(grad_e))
    assert grad_e[1].item() != 0.0 and grad_e[2].item() != 0.0


def test_quantifiers_multi_dim_and_mixed_empty_rows() -> None:
    x = torch.tensor([[0.2, 0.8], [0.4, 0.6]], requires_grad=True)
    assert torch.isclose(forall(x, dim=[0, 1], p=2, eps=1e-4), forall(x.reshape(-1), dim=0, p=2, eps=1e-4), atol=1e-6)
    assert torch.isclose(exists(x, dim=[0, 1], p=2, eps=1e-4), exists(x.reshape(-1), dim=0, p=2, eps=1e-4), atol=1e-6)

    mask = torch.tensor([[False, False], [True, False]])
    out_f = forall_masked(x, mask, dim=1, p=2, eps=1e-4)
    out_e = exists_masked(x, mask, dim=1, p=2, eps=1e-4)
    assert torch.isclose(out_f[0], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(out_f[1], torch.tensor(0.4), atol=1e-3)
    assert torch.isclose(out_e[0], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(out_e[1], torch.tensor(0.4), atol=1e-3)

    gf = torch.autograd.grad(out_f.sum(), x, retain_graph=True)[0]
    ge = torch.autograd.grad(out_e.sum(), x)[0]
    assert torch.all(torch.isfinite(gf)) and torch.all(torch.isfinite(ge))
    assert torch.all(gf[0] == 0.0) and gf[1, 1].item() == 0.0
    assert torch.all(ge[0] == 0.0) and ge[1, 1].item() == 0.0


def test_quantifier_edge_gradients_finite_with_eps() -> None:
    eps = 1e-4
    x_zeros = torch.tensor([0.0, 0.0, 0.0], requires_grad=True)
    y_exists = exists(x_zeros, dim=0, p=2, eps=eps)
    g_exists = torch.autograd.grad(y_exists, x_zeros)[0]
    assert torch.all(torch.isfinite(g_exists))

    x_ones = torch.tensor([1.0, 1.0, 1.0], requires_grad=True)
    y_forall = forall(x_ones, dim=0, p=2, eps=eps)
    g_forall = torch.autograd.grad(y_forall, x_ones)[0]
    assert torch.all(torch.isfinite(g_forall))


def test_sat_agg_and_loss() -> None:
    a1 = torch.tensor(0.8, requires_grad=True)
    a2 = torch.tensor(0.6, requires_grad=True)
    agg = sat_agg([a1, a2], p=2, eps=1e-4)
    expected = forall(torch.tensor([0.8, 0.6]), dim=0, p=2, eps=1e-4)
    assert torch.isclose(agg, expected, atol=1e-6)

    loss = sat_loss([a1, a2], p=2, eps=1e-4)
    assert torch.isclose(loss, 1.0 - agg, atol=1e-6)
    g1, g2 = torch.autograd.grad(loss, (a1, a2))
    assert g1.item() < 0.0 and g2.item() < 0.0
