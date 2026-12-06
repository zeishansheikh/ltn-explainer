# Explaining `experiments/exp2_smokers.py`

## 1. What this module does
[`experiments/exp2_smokers.py`](../experiments/exp2_smokers.py) reproduces **Experiment 2 (Smokers-Friends-Cancer)** from `SPEC.md` Sec. 6 E2 and Paper Sec. 4.7 (Eqs. 46–59). It models 14 people (`a..n` in groups `X1 = {a..h}` and `X2 = {i..n}`) as learnable `R^5` embedding vectors, defines `Smokes(x)`, `Cancer(x)`, and `Friends(x, y)` as small MLPs on those embeddings, builds a `KnowledgeBase` with facts (46)–(51) and rules (52)–(57), and trains all embeddings and MLPs jointly via `kb.loss()`.

## 2. Why this experiment matters
This is LTN's flagship **semi-supervised relational learning** demo:
- **No person has fixed features**: the `R^5` embeddings are learned from scratch (`U(0, 1)`) solely to satisfy the facts and rules.
- **Inconsistent facts**: person `f` (and `g`) smokes (`S`) without cancer (`¬C` in `X1`), which conflicts with rule `(56) ∀x (Smokes(x) -> Cancer(x))`. Fuzzy Real Logic softens those values (`Smokes(f) ≈ 0.90`, `Cancer(f) ≈ 0.10`) instead of crashing like crisp FOL.
- **Zero-shot relational inference**: Group 2 (`X2`) has **no Cancer facts**, yet rule `(56)` infers `Cancer(j) ≈ 0.98` and `Cancer(n) ≈ 0.97` for Group 2 smokers!
- **Shared code path**: Training (`kb.loss()` with `trace=None`) and query explanation (`kb.query(..., trace=True, forall_p=5.0)`) evaluate the exact same AST and `KnowledgeBase`.

## 3. How the formulas map to lines of code

| Paper / SPEC Formula | Code Location | Explanation |
|---|---|---|
| `G(a)..G(n) ∈ R^5` init `U(0, 1)` | `SmokersModel.__init__` | `nn.Parameter(torch.rand((14, 5)))`; constants `a..n` and variables `x, y, p, q` read live slices. |
| `Smokes`, `Cancer`, `Friends` MLPs | `UnaryPredicateMLP`, `BinaryPredicateMLP` | `Linear(5 or 10, 8) -> ELU -> Linear(8, 8) -> ELU -> Linear(8, 1) -> Sigmoid` (Table A.3). |
| Facts `(46)-(51)` | `build_smokers_kb` | Registered with `tag="fact"` (`u < v` for `(47)` per `DECISIONS.md`). |
| Rules `(52)-(53)` (`p=6`) | `build_smokers_kb` | `forall x: ~Friends(x, x)` and `forall x, y: Friends(x, y) -> Friends(y, x)` with `p=6.0`. |
| Rule `(54)` (`exists` schedule) | `build_smokers_kb` + `run_single` | `forall x: exists y: Friends(x, y)` with `exists_p = 1.0` for `epoch <= 200`, `6.0` after. |
| Rules `(55)-(57)` (`p=2`) | `build_smokers_kb` | Smoking propagation, `Smokes(x) -> Cancer(x)`, and `~Cancer(x) -> ~Smokes(x)`. |
| `SatAgg` (`p=2`) & `loss = 1 - SatAgg` | `run_single`: `kb.loss(exists_p=exists_p)` | Evaluated with `trace=None`, optimized by Adam (`lr=0.001`). |
| Queries `(58)` `φ1`, `(59)` `φ2` | `eval_queries_no_trace`, `save_outputs` | Evaluated with query-time `forall_p=5.0`, plus `trace=True` at end for `example_traces.json`. |

## 4. Tiny worked example (`(56)` & `φ1` on inconsistent `f`)
Suppose after training:
- `Smokes(a) = 0.999, Cancer(a) = 0.993` (consistent)
- `Smokes(f) = 0.902, Cancer(f) = 0.100` (softened inconsistent pair)
Using plain Reichenbach implication (`I(u, v) = 1 - u + u*v`):
1. Inside rule `(56) Smokes(x) -> Cancer(x)`:
   - For `a`: `1 - 0.999 + 0.999 * 0.993 ≈ 0.993`.
   - For `f`: `1 - 0.902 + 0.902 * 0.100 = 0.098 + 0.090 = 0.188` (outlier pulling `(56)` down, softened from `0.0`).
2. Inside query `φ1 = ∀p: Cancer(p) -> Smokes(p)`:
   - For `a`: `1 - 0.993 + 0.993 * 0.999 ≈ 0.999`.
   - For `f`: `1 - 0.100 + 0.100 * 0.902 ≈ 0.990` (so `f` does NOT violate `Cancer -> Smokes`!).
   - With Group 2 smokers `j, n` inferred to have Cancer (`~0.98`) and Group 2 non-smokers near `0`, `φ1` reaches `0.9713` (`seed=3`).

## 5. Three likely viva questions and answers

1. **Why do axioms (52) and (53) use `p = 6` while (55)–(57) use `p = 2`?**
   In `A'_pME`, larger `p` makes `forall` closer to strict `min`, giving little tolerance for counterexamples. Anti-reflexivity `(52)` and symmetry `(53)` should hold universally, whereas `(55)`–`(57)` are soft/statistical rules with known exceptions (like `f` and `g`, or non-smoking friends of smokers), so `p = 2` allows outliers without collapsing the rest of the KB.

2. **Why does `exists` in axiom (54) switch from `p = 1` (epochs ≤ 200) to `p = 6` (after epoch 200)?**
   At initialization, `p = 1` averages over all `y`, sending smooth gradients to all candidate friends so the network learns overall structure; after epoch 200, `p = 6` turns `exists` into a smooth `max` so each person only needs *at least one* strong friend rather than many partial friends.

3. **Why can `φ1 = ∀p (Cancer(p) -> Smokes(p))` vary across random seeds?**
   Group 2 (`X2`) has no `Cancer` facts, and rules `(56) Smokes -> Cancer` and `(57) ¬Cancer -> ¬Smokes` only constrain smokers (`j, n`) to have cancer—they are already satisfied (`1.0`) for non-smokers regardless of `Cancer(p)`. Thus `Cancer` on Group 2 non-smokers (`i, k, l, m`) is under-constrained by the KB; on seeds like `seed=3` it stays near `0` (`φ1 = 0.9713`), while on other seeds (`0, 2`) one individual can drift upward.
