"""Stable Product Real Logic connectives in PyTorch (SPEC Sec. 2, Paper Sec. 2.4)."""

import torch


def _as_tensor(x: torch.Tensor | float) -> torch.Tensor:
    """Convert scalar inputs to a float32 tensor without copying existing tensors."""
    if isinstance(x, torch.Tensor):
        return x
    return torch.tensor(x, dtype=torch.float32)


def pi0(a: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Project [0, 1] -> (0, 1] via (1 - eps) * a + eps (Paper Eq. 13, SPEC Sec. 2)."""
    a = _as_tensor(a)
    return (1.0 - eps) * a + eps


def pi1(a: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Project [0, 1] -> [0, 1) via (1 - eps) * a (Paper Eq. 14, SPEC Sec. 2)."""
    a = _as_tensor(a)
    return (1.0 - eps) * a


def Not(a: torch.Tensor) -> torch.Tensor:
    """Standard fuzzy negation: 1 - a (Paper Eq. 7 & 15, SPEC Sec. 2)."""
    a = _as_tensor(a)
    return 1.0 - a


def And(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Stable product conjunction T'_P(a, b) = pi0(a) * pi0(b) (Paper Eq. 8 & 16, SPEC Sec. 2)."""
    a = _as_tensor(a)
    b = _as_tensor(b)
    return pi0(a, eps=eps) * pi0(b, eps=eps)


def Or(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Stable probabilistic sum disjunction S'_P(a, b) = a1 + b1 - a1 * b1 (Paper Eq. 9 & 17, SPEC Sec. 2)."""
    a = _as_tensor(a)
    b = _as_tensor(b)
    a1 = pi1(a, eps=eps)
    b1 = pi1(b, eps=eps)
    return a1 + b1 - a1 * b1


def Implies(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Stable Reichenbach implication I'_R(a, b) = 1 - pi0(a) + pi0(a) * pi1(b) (Paper Eq. 10 & 18, SPEC Sec. 2)."""
    a = _as_tensor(a)
    b = _as_tensor(b)
    a0 = pi0(a, eps=eps)
    b1 = pi1(b, eps=eps)
    return 1.0 - a0 + a0 * b1


def Iff(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Stable biconditional: And(Implies(a, b), Implies(b, a)) (SPEC Sec. 2)."""
    return And(Implies(a, b, eps=eps), Implies(b, a, eps=eps), eps=eps)
