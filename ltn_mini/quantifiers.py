"""Fuzzy quantifiers (Forall, Exists, and guarded masked versions) in PyTorch (SPEC Sec. 2–3)."""

from collections.abc import Sequence
import torch

from ltn_mini.operators import pi0, pi1


def _normalize_dims(ndim: int, dim: int | Sequence[int]) -> tuple[int, ...]:
    """Convert an int or sequence of ints into a canonical tuple of non-negative dims."""
    if isinstance(dim, int):
        raw_dims = (dim,)
    else:
        raw_dims = tuple(dim)
    if len(raw_dims) == 0:
        raise ValueError("dim must not be empty")
    norm = tuple(d if d >= 0 else ndim + d for d in raw_dims)
    for d in norm:
        if d < 0 or d >= ndim:
            raise IndexError(f"Dimension {d} out of range for tensor with {ndim} dims")
    if len(set(norm)) != len(norm):
        raise ValueError(f"Duplicate dimensions in {raw_dims}")
    return norm


def _empty_reduced_shape(shape: tuple[int, ...], dims: tuple[int, ...], keepdim: bool) -> tuple[int, ...]:
    """Compute output shape after reducing over ``dims``."""
    if keepdim:
        return tuple(1 if i in dims else s for i, s in enumerate(shape))
    return tuple(s for i, s in enumerate(shape) if i not in dims)


def forall(
    x: torch.Tensor,
    dim: int | Sequence[int] = 0,
    p: float = 2.0,
    eps: float = 1e-4,
    keepdim: bool = False,
) -> torch.Tensor:
    """Universal quantifier A'_pME over ``dim`` (Paper Eq. 12 & 20, SPEC Sec. 2).

    A'_pME(x) = 1 - (mean((1 - pi1(x))^p))^(1/p).
    Returns 1.0 if any reduced dimension has size 0 (empty semantics, SPEC Sec. 3).
    """
    if p < 1:
        raise ValueError(f"Exponent p must be >= 1, got {p}")
    dims = _normalize_dims(x.ndim, dim)
    if any(x.shape[d] == 0 for d in dims):
        out_shape = _empty_reduced_shape(x.shape, dims, keepdim)
        return torch.ones(out_shape, dtype=x.dtype, device=x.device)
    err = torch.pow(1.0 - pi1(x, eps=eps), p)
    mean_err = torch.mean(err, dim=dims, keepdim=keepdim)
    return 1.0 - torch.pow(mean_err, 1.0 / p)


def exists(
    x: torch.Tensor,
    dim: int | Sequence[int] = 0,
    p: float = 1.0,
    eps: float = 1e-4,
    keepdim: bool = False,
) -> torch.Tensor:
    """Existential quantifier A'_pM over ``dim`` (Paper Eq. 11 & 19, SPEC Sec. 2).

    A'_pM(x) = (mean(pi0(x)^p))^(1/p).
    Returns 0.0 if any reduced dimension has size 0 (empty semantics, SPEC Sec. 3).
    """
    if p < 1:
        raise ValueError(f"Exponent p must be >= 1, got {p}")
    dims = _normalize_dims(x.ndim, dim)
    if any(x.shape[d] == 0 for d in dims):
        out_shape = _empty_reduced_shape(x.shape, dims, keepdim)
        return torch.zeros(out_shape, dtype=x.dtype, device=x.device)
    val = torch.pow(pi0(x, eps=eps), p)
    mean_val = torch.mean(val, dim=dims, keepdim=keepdim)
    return torch.pow(mean_val, 1.0 / p)


def forall_masked(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int | Sequence[int] = 0,
    p: float = 2.0,
    eps: float = 1e-4,
    keepdim: bool = False,
) -> torch.Tensor:
    """Guarded universal quantifier A'_pME over entries where ``mask`` is True (Paper Eq. 6 & 20, SPEC Sec. 3).

    Masked-out entries receive zero gradient. Empty masked groups return 1.0.
    """
    if p < 1:
        raise ValueError(f"Exponent p must be >= 1, got {p}")
    dims = _normalize_dims(x.ndim, dim)
    if any(x.shape[d] == 0 for d in dims):
        out_shape = _empty_reduced_shape(x.shape, dims, keepdim)
        return torch.ones(out_shape, dtype=x.dtype, device=x.device)

    m = torch.broadcast_to(mask.to(dtype=torch.bool, device=x.device), x.shape)
    # Replace masked-out x with 0.0 before pow so neither gradients nor NaNs leak from masked entries.
    safe_x = torch.where(m, x, torch.zeros_like(x))
    terms = torch.where(m, torch.pow(1.0 - pi1(safe_x, eps=eps), p), torch.zeros_like(x))

    count = m.to(dtype=x.dtype).sum(dim=dims, keepdim=keepdim)
    non_empty = count > 0
    safe_count = torch.where(non_empty, count, torch.ones_like(count))
    sum_terms = terms.sum(dim=dims, keepdim=keepdim)
    # Use 1.0 as dummy mean on empty slices so pow(..., 1/p) stays finite during backprop.
    safe_mean = torch.where(non_empty, sum_terms / safe_count, torch.ones_like(sum_terms))
    agg = 1.0 - torch.pow(safe_mean, 1.0 / p)
    return torch.where(non_empty, agg, torch.ones_like(agg))


def exists_masked(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int | Sequence[int] = 0,
    p: float = 1.0,
    eps: float = 1e-4,
    keepdim: bool = False,
) -> torch.Tensor:
    """Guarded existential quantifier A'_pM over entries where ``mask`` is True (Paper Eq. 6 & 19, SPEC Sec. 3).

    Masked-out entries receive zero gradient. Empty masked groups return 0.0.
    """
    if p < 1:
        raise ValueError(f"Exponent p must be >= 1, got {p}")
    dims = _normalize_dims(x.ndim, dim)
    if any(x.shape[d] == 0 for d in dims):
        out_shape = _empty_reduced_shape(x.shape, dims, keepdim)
        return torch.zeros(out_shape, dtype=x.dtype, device=x.device)

    m = torch.broadcast_to(mask.to(dtype=torch.bool, device=x.device), x.shape)
    # Replace masked-out x with 1.0 before pow so neither gradients nor NaNs leak from masked entries.
    safe_x = torch.where(m, x, torch.ones_like(x))
    terms = torch.where(m, torch.pow(pi0(safe_x, eps=eps), p), torch.zeros_like(x))

    count = m.to(dtype=x.dtype).sum(dim=dims, keepdim=keepdim)
    non_empty = count > 0
    safe_count = torch.where(non_empty, count, torch.ones_like(count))
    sum_terms = terms.sum(dim=dims, keepdim=keepdim)
    # Use 1.0 as dummy mean on empty slices so pow(..., 1/p) stays finite during backprop.
    safe_mean = torch.where(non_empty, sum_terms / safe_count, torch.ones_like(sum_terms))
    agg = torch.pow(safe_mean, 1.0 / p)
    return torch.where(non_empty, agg, torch.zeros_like(agg))
