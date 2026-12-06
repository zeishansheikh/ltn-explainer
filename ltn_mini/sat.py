"""Knowledge-base satisfiability aggregation and loss (SPEC Sec. 4, Paper Def. 5 & Sec. 3.2)."""

from collections.abc import Sequence
import torch

from ltn_mini.quantifiers import forall


def sat_agg(
    axiom_values: torch.Tensor | Sequence[torch.Tensor],
    p: float = 2.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Aggregate closed axiom truth values via Forall A'_pME (Paper Def. 5, SPEC Sec. 4)."""
    if isinstance(axiom_values, torch.Tensor):
        vec = axiom_values.reshape(-1)
    else:
        if len(axiom_values) == 0:
            return torch.tensor(1.0, dtype=torch.float32)
        scalars = []
        for v in axiom_values:
            t = v if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32)
            if t.numel() != 1:
                raise ValueError(f"Each axiom value must be scalar, got shape {tuple(t.shape)}")
            scalars.append(t.reshape(()))
        vec = torch.stack(scalars, dim=0)
    return forall(vec, dim=0, p=p, eps=eps)


def sat_loss(
    axiom_values: torch.Tensor | Sequence[torch.Tensor],
    p: float = 2.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Compute LTN training loss = 1 - SatAgg(K) (SPEC Sec. 4, Paper Sec. 3.2)."""
    return 1.0 - sat_agg(axiom_values, p=p, eps=eps)
