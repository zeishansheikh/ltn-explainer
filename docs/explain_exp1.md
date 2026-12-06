# Explaining `experiments/exp1_binary.py`

## 1. What this module does
[`experiments/exp1_binary.py`](../experiments/exp1_binary.py) reproduces **Experiment 1 (Binary Classification on the Unit Square)** from `SPEC.md` Sec. 6 E1 and Paper Sec. 4.1 (Eqs. 25–26). It trains a neural predicate `A(x)` over 2-D points `x ∈ [0, 1]^2` to output `~1` inside the disk `||x - (0.5, 0.5)|| < 0.09` and `~0` outside, using only LTN axioms (`∀x+ A(x+)` and `∀x- ¬A(x-)`) and `SatAgg` loss—without calling `BCELoss`.

## 2. Why this experiment matters
This is the simplest end-to-end demonstration of LTN learning:
- A **predicate** `A(x)` is just a PyTorch MLP ending in `Sigmoid` (`BinaryPredicateA`).
- The two **axioms** replace traditional cross-entropy labels: positive samples must satisfy `A(x+)` and negative samples must satisfy `¬A(x-) = 1 - A(x-)`.
- It highlights a key LTN insight (Paper p. 21): **accuracy can reach ~97–100% long before satisfaction (`SatAgg`) finishes climbing toward 1.0**, because accuracy only checks whether `A(x) ≥ 0.5`, whereas `A'_pME` (`p=2`) penalizes every deviation `1 - A(x+)` and `A(x-)` until predictions approach `1.0` and `0.0`.

## 3. How the formulas map to lines of code

| Paper / SPEC Formula | Code Location | Explanation |
|---|---|---|
| `G(x+) = {d ∈ G(x) : ||d - (0.5, 0.5)|| < 0.09}` | `make_dataset` | Computes Euclidean distance to `(0.5, 0.5)` and splits 50/50 into train and test. |
| `G(A \| θ)(x) = sigmoid(MLP_θ(x))` | `BinaryPredicateA.forward` | `Linear(2,16) -> ELU -> Linear(16,16) -> ELU -> Linear(16,1) -> Sigmoid` (Paper Table A.3). |
| `(25) ∀x+ A(x+)` (`A'_pME`, `p=2`) | `run_single`: `ax_pos = forall(preds[yb], dim=0, p=p, eps=eps)` | Aggregates `A(x)` over positive examples in the mini-batch (`1.0` if a batch has 0 positives). |
| `(26) ∀x- ¬A(x-)` (`A'_pME`, `p=2`) | `run_single`: `ax_neg = forall(Not(preds[~yb]), dim=0, p=p, eps=eps)` | Applies `Not(a) = 1 - a` to negative examples and aggregates with `forall`. |
| `loss = 1 - SatAgg([ax_pos, ax_neg])` | `run_single`: `loss = sat_loss([ax_pos, ax_neg], p=p, eps=eps)` | Combines both axioms using `forall(..., p=2)` and minimizes `1 - SatAgg` with Adam (`lr=0.001`). |
| Truth queries `A(x)` for accuracy | `evaluate_split`: `(preds >= 0.5) == y` | Measures classification accuracy (threshold `0.5`) and full-split `SatAgg`. |

## 4. Tiny worked example (by hand)
Suppose a tiny batch has 2 positives with `A(x+) = [0.8, 0.6]` and 2 negatives with `A(x-) = [0.1, 0.3]`, using `p = 2` and `ε = 0`:
1. Axiom 1 (`∀x+ A(x+)`):
   - Errors from 1: `[0.2, 0.4]`.
   - `RMSE = sqrt((0.04 + 0.16) / 2) = sqrt(0.10) ≈ 0.3162`.
   - `ax_pos = 1 - 0.3162 = 0.6838`.
2. Axiom 2 (`∀x- ¬A(x-)`):
   - `Not([0.1, 0.3]) = [0.9, 0.7]`, errors from 1: `[0.1, 0.3]`.
   - `RMSE = sqrt((0.01 + 0.09) / 2) = sqrt(0.05) ≈ 0.2236`.
   - `ax_neg = 1 - 0.2236 = 0.7764`.
3. `SatAgg([0.6838, 0.7764], p=2)`:
   - Errors from 1: `[0.3162, 0.2236]`.
   - `RMSE = sqrt((0.10 + 0.05) / 2) = sqrt(0.075) ≈ 0.2739`.
   - `SatAgg ≈ 1 - 0.2739 = 0.7261`, so `loss ≈ 0.2739`.
4. Notice accuracy on this batch is already `4/4 = 100%` (both positives `≥ 0.5`, both negatives `< 0.5`), even though `SatAgg = 0.7261 < 1.0`.

## 5. Three likely viva questions and answers

1. **Why do we use 1000 points by default instead of the paper's 100 points?**
   A disk of radius `0.09` inside the unit square `[0, 1]^2` has area `π · 0.09^2 ≈ 0.0254` (only ~2.5% of points). With 100 points (50 train / 50 test), a split often contains only 0–2 positives, making training unstable; with 1000 points, each split has ~12–13 positives. The `--n_points 100` CLI flag is preserved to test the paper's exact count.

2. **What happens in a mini-batch of 64 points if zero positive points are sampled?**
   Because `forall` implements empty semantics (`SPEC.md` §3), `forall(preds[yb])` on an empty slice returns `1.0` with zero gradient for that axiom, so the step updates only on `∀x- ¬A(x-)` without crashing or producing `NaN`.

3. **Why can accuracy reach ~98% in 100 epochs (`--quick`) while `SatAgg` is still around `0.47`?**
   Accuracy only requires crossing the `0.5` decision boundary (`A(x+) ≥ 0.5`, `A(x-) < 0.5`). `SatAgg` (`A'_pME` with `p=2`) equals `1 - RMSE` to target `1.0`, so pushing predictions from e.g. `0.6` toward `0.99` keeps increasing `SatAgg` long after classification accuracy has saturated.
