"""Equivalence test proving generic ltn_mini.logic matches vectorized E3 satisfaction (SPEC Sec. 6 E3)."""

import torch

from experiments.exp3_digits import (
    build_digit_addition_formula,
    sat_generic_from_probs,
    sat_vectorized_from_probs,
)


def test_generic_vs_vectorized_digit_addition_equivalence() -> None:
    torch.manual_seed(42)
    batch = 8
    # Random CNN logits -> softmax probabilities
    logits_x = torch.randn((batch, 10), requires_grad=True)
    logits_y = torch.randn((batch, 10), requires_grad=True)
    probs_x = torch.softmax(logits_x, dim=-1)
    probs_y = torch.softmax(logits_y, dim=-1)
    n_sum = torch.randint(0, 19, (batch,))

    formula = build_digit_addition_formula()

    for p_exists in (1.0, 2.0, 6.0):
        for eps in (1e-4, 0.0):
            sat_gen = sat_generic_from_probs(
                probs_x, probs_y, n_sum, p_exists=p_exists, p_forall=2.0, eps=eps, formula=formula
            )
            sat_vec = sat_vectorized_from_probs(
                probs_x, probs_y, n_sum, p_exists=p_exists, p_forall=2.0, eps=eps
            )
            assert torch.isclose(sat_gen, sat_vec, atol=1e-5), (
                f"Mismatch for p_exists={p_exists}, eps={eps}: generic={sat_gen.item()} vs vec={sat_vec.item()}"
            )

    # Also verify gradients match closely for eps=1e-4, p_exists=2.0
    sat_g = sat_generic_from_probs(probs_x, probs_y, n_sum, p_exists=2.0, eps=1e-4, formula=formula)
    gx_g, gy_g = torch.autograd.grad(sat_g, (logits_x, logits_y), retain_graph=True)

    sat_v = sat_vectorized_from_probs(probs_x, probs_y, n_sum, p_exists=2.0, eps=1e-4)
    gx_v, gy_v = torch.autograd.grad(sat_v, (logits_x, logits_y))

    assert torch.allclose(gx_g, gx_v, atol=1e-5)
    assert torch.allclose(gy_g, gy_v, atol=1e-5)
