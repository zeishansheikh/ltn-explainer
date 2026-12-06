# Explaining `operators.py`, `quantifiers.py`, and `sat.py`

## 1. What these modules do
- [`ltn_mini/operators.py`](../ltn_mini/operators.py): Implements element-wise, differentiable fuzzy logic connectives (`Not`, `And`, `Or`, `Implies`, `Iff`) and the stability projections (`pi0`, `pi1`) from **Stable Product Real Logic** (Paper Sec. 2.4, Eqs. 7–18; `SPEC.md` Sec. 2).
- [`ltn_mini/quantifiers.py`](../ltn_mini/quantifiers.py): Implements universal (`forall`) and existential (`exists`) aggregation over one or more tensor axes, plus guarded (`forall_masked`, `exists_masked`) quantifiers that aggregate only over entries where a non-differentiable Boolean mask is `True` (Paper Sec. 2.3–2.4, Eqs. 6, 11–12, 19–20; `SPEC.md` Sec. 2–3).
- [`ltn_mini/sat.py`](../ltn_mini/sat.py): Implements `sat_agg` (universal aggregation over all axiom truth values in the Knowledge Base) and `sat_loss = 1 - sat_agg` (Paper Def. 5 & Sec. 3.2; `SPEC.md` Sec. 4).

## 2. Why Stable Product Real Logic is needed
Plain Product Real Logic (`eps=0`) has edge cases where gradient descent breaks:
- **Vanishing gradients**: `And(0, 0)` has partial derivatives `∂(ab)/∂a = b = 0` and `∂(ab)/∂b = a = 0`, so both inputs get stuck at `0`. Likewise `Or(1, 1)` has `0` gradient (`∂(a+b-ab)/∂a = 1 - b = 0`), and `Implies(0, 1)` has `0` gradient (`∂(1-a+ab)/∂a = b - 1 = 0`, `∂/∂b = a = 0`).
- **Exploding gradients**: For `p > 1`, `Exists([0, ..., 0])` takes `(mean(a^p))^(1/p)` whose derivative blows up as `sum(a^p) -> 0`; `Forall([1, ..., 1])` takes `1 - (mean((1-a)^p))^(1/p)` whose derivative blows up as `sum((1-a)^p) -> 0`.

Projecting inputs away from `0` (`pi0(a) = (1 - eps) * a + eps`, mapping `[0, 1] -> (0, 1]`) or away from `1` (`pi1(a) = (1 - eps) * a`, mapping `[0, 1] -> [0, 1)`) keeps all derivatives finite and non-zero at the corners.

## 3. How formulas map to lines of code

| Paper / SPEC Formula | Code Location | Exact Expression |
|---|---|---|
| `π0(a) = (1 − ε)a + ε` (Eq. 13) | `operators.py::pi0` | `(1.0 - eps) * a + eps` |
| `π1(a) = (1 − ε)a` (Eq. 14) | `operators.py::pi1` | `(1.0 - eps) * a` |
| `N_S(a) = 1 − a` (Eq. 7, 15) | `operators.py::Not` | `1.0 - a` |
| `T'_P(a, b) = π0(a)·π0(b)` (Eq. 16) | `operators.py::And` | `pi0(a, eps=eps) * pi0(b, eps=eps)` |
| `S'_P(a, b) = π1(a)+π1(b)−π1(a)π1(b)` (Eq. 17) | `operators.py::Or` | `a1 + b1 - a1 * b1` |
| `I'_R(a, b) = 1 − π0(a) + π0(a)π1(b)` (Eq. 18) | `operators.py::Implies` | `1.0 - a0 + a0 * b1` |
| `Iff(a, b)` (`SPEC §2`) | `operators.py::Iff` | `And(Implies(a, b, eps=eps), Implies(b, a, eps=eps), eps=eps)` |
| `A'_pME` (Eq. 12, 20) | `quantifiers.py::forall` | `1.0 - torch.pow(torch.mean(torch.pow(1.0 - pi1(x, eps=eps), p), dim=dims), 1.0 / p)` |
| `A'_pM` (Eq. 11, 19) | `quantifiers.py::exists` | `torch.pow(torch.mean(torch.pow(pi0(x, eps=eps), p), dim=dims), 1.0 / p)` |
| Guarded `Q x : m(x) φ(x)` (Eq. 6) | `quantifiers.py::forall_masked`, `exists_masked` | Replaces masked-out entries with safe dummy values before `pow`, sums over `m`, divides by `count`, returns `1.0` (`forall`) or `0.0` (`exists`) when `count == 0` |
| `SatAgg(K)` & `loss` (`SPEC §4`) | `sat.py::sat_agg`, `sat_loss` | `forall(vec, dim=0, p=p, eps=eps)` and `1.0 - sat_agg(...)` |

## 4. Tiny worked example (by hand)
Suppose we check `Smokes(x) -> Cancer(x)` on a person where `Smokes = 0.9`, `Cancer = 0.1`, using plain Reichenbach implication (`eps = 0`):
1. `Implies(0.9, 0.1) = 1 - 0.9 + (0.9)(0.1) = 0.1 + 0.09 = 0.19`.
2. Now suppose we have two axioms with truth values `[0.19, 0.91]` and compute `SatAgg` with `p = 2, eps = 0`:
   - Errors from 1: `1 - 0.19 = 0.81`, `1 - 0.91 = 0.09`.
   - Mean squared error: `(0.81^2 + 0.09^2) / 2 = (0.6561 + 0.0081) / 2 = 0.3321`.
   - `SatAgg = 1 - sqrt(0.3321) ≈ 1 - 0.5763 = 0.4237`.
   - `sat_loss = 1 - SatAgg ≈ 0.5763`.

Guarded quantifier vs implication (`eps = 0, p = 1`, `m = [0, 1, 1]`, `φ = [0.2, 0.7, 0.8]`):
- `∀x (m(x) -> φ(x))`: `m -> φ = [1.0, 0.7, 0.8]`, mean = `(1.0 + 0.7 + 0.8) / 3 = 0.8333...`.
- `∀x : m(x) φ(x)`: keeps only indices where `m == 1`, so mean of `[0.7, 0.8]` = `0.75`, and `φ[0] = 0.2` receives zero gradient.

## 5. Three likely viva questions and answers

1. **Why is Stable Product `And` (`T'_P`) no longer a mathematical t-norm?**
   A t-norm must satisfy the identity law `T(a, 1) = a` for all `a ∈ [0, 1]`. In Stable Product, `T'_P(a, 1) = π0(a) · π0(1) = ((1 - ε)a + ε) · 1 = (1 - ε)a + ε ≠ a` whenever `a < 1` and `ε > 0`. We trade exact identity at `ε = 1e-4` for non-vanishing, finite gradients everywhere on `[0, 1]`.

2. **What does the exponent `p` do in `forall` (`A'_pME`) and `exists` (`A'_pM`)?**
   When `p = 1` (and `ε = 0`), both reduce to the simple arithmetic mean. As `p` increases, `A'_pME` puts higher weight on small truth values (larger `1 - a_i`), behaving like a smooth `min`; `A'_pM` puts higher weight on large truth values (`a_i`), behaving like a smooth `max`.

3. **Why can't we just zero out masked entries in `forall_masked` before calling `pi1` or `pi0`?**
   Because `pi0(0) = ε ≠ 0` and `1 - pi1(0) = 1 ≠ 0`! Masking must zero out the *post-projection power terms* (`terms`), AND for `count == 0` (empty mask) we must avoid `pow(0, 1/p)` during backprop (`0 * inf = NaN` inside `torch.where`). So `quantifiers.py` substitutes safe dummy values before `pow` and substitutes `1.0` as a dummy mean on empty slices before selecting the empty-semantics constant (`1.0` for `forall`, `0.0` for `exists`).
