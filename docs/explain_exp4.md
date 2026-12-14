# Explaining `experiments/exp4_refutation.py`

## 1. What this module does
[`experiments/exp4_refutation.py`](../experiments/exp4_refutation.py) implements **Experiment 4 (Reasoning by Refutation: `A ∨ B ⊨ A`)** from `SPEC.md` Sec. 5 & Sec. 6 E4 and Paper Sec. 3.4 & Sec. 4.8 (Eqs. 21–24, 60–61). It compares two ways of testing logical consequence in Real Logic on two learnable scalar truth values `a = G(A)` and `b = G(B)` (initialized at `0.0`, clamped to `[0, 1]`):
- **Option 1 (Querying after learning)**: Runs 10 optimizations minimizing `1 - G(K) = 1 - (a + b - ab)`. Every run converges symmetrically to `a = b = 1`, yielding `G(A) = 1 >= q = 0.95` and falsely failing to find a counterexample.
- **Option 2 (Reasoning by refutation)**: Minimizes `G(φ) + elu(α, β·(q - G(K)))` (`q = 0.95, α = 0.05, β = 10`), which first pushes `G(K)` above `q` and then drives `G(φ) = a` down to `0`, converging to `(a = 0, b = 1)` and refuting `A ∨ B ⊨ A`.

## 2. Why reasoning by refutation is needed
In crisp logic, `A ∨ B ⊨ A` is **false** because `(A=False, B=True)` makes `A ∨ B` true while `A` is false. In LTN, maximizing `G(K) = a + b - ab` from `(0, 0)` gives symmetric gradients `∂G(K)/∂a = 1 - b` and `∂G(K)/∂b = 1 - a`, so gradient ascent walks straight along the diagonal `a = b` to `(1, 1)`—missing the entire counterexample region (`a < 0.95, a + b - ab >= 0.95`). Note that under the paper's `a = b = 0` initialization and deterministic Adam, all 10 runs of Option 1 are identical repetitions of a single trajectory, not 10 independent trials. With `--random_init` (`a, b ~ U(0, 1)`, seeds `0..9`), Option 1 only happens to find weak counterexamples when `b_init > a_init` (`3/10` seeds: `a = 0.6606, 0.7331, 0.7096` with `b = 1.0`), while `7/10` seeds still saturate `a = 1.0`; by contrast, Option 2 converges to the exact counterexample `(a = 0.0, b = 1.0)` on **10/10** random initializations because it solves the dual problem (Paper Eq. 22): actively searching for parameters where `G(K) >= q` **and** `G(φ) < q`.

## 3. How formulas map to lines of code

| Paper / SPEC Formula | Code Location | Explanation |
|---|---|---|
| `G(K) = a + b - ab` (`S_P`, `eps=0`, Eq. 61) | `Or(a, b, eps=0.0)` | Uses `ltn_mini.operators.Or` with `eps=0.0` (probabilistic sum). |
| `a, b ∈ [0, 1]` init `0` (`SPEC §6 E4`) | `_optimize_run` | Initializes `nn.Parameter(0.0)` and applies `clamp_(0.0, 1.0)` after `optimizer.step()`. |
| `elu(α, β(q - G(K)))` (Eq. 24) | `elu_soft_constraint` | `torch.where(g_k <= q, beta * (q - g_k), alpha * (torch.exp(q - g_k) - 1.0))`. |
| Option 1: `argmax G(K)` | `_optimize_run` (`query_after_learning`) | Minimizes `1.0 - g_k` for 5,000 Adam steps (`lr=0.001`), 10 runs. |
| Option 2: `argmin G(φ) + elu(...)` (Eq. 24) | `_optimize_run` (`refutation`) | Minimizes `a + elu_soft_constraint(g_k, q=0.95, alpha=0.05, beta=10.0)`. |
| 3-case decision rule (`SPEC §5`, Eq. 23) | `refutation_decision` | Returns `consequence_holds` (`G*(K)<q`), `assumed_to_hold` (`G*(K)>=q, G*(φ)>=q`), or `refuted` (`G*(K)>=q, G*(φ)<q`). |

## 4. Tiny worked example (gradients at `(a, b) = (0, 0)` and `(0, 1)`)
1. **Option 1 at `(0, 0)`**: `G(K) = 0`, `∂(1 - G(K))/∂a = -(1 - b) = -1`, `∂(1 - G(K))/∂b = -(1 - a) = -1`. Both `a` and `b` increase equally, staying on `a = b` until `(1, 1)`.
2. **Option 2 (`q = 0.95, α = 0.05, β = 10`)**:
   - At `(0, 0)`, `G(K) = 0 <= q`, so `loss = 0 + 10*(0.95 - 0) = 9.5`. Gradients wrt `a, b`: `∂loss/∂a = 1 - 10*(1 - 0) = -9` (`a` rises), `∂loss/∂b = -10` (`b` rises slightly faster).
   - Once `G(K) > 0.95` (say `a = 0.7, b = 0.9`, `G(K) = 0.97`), the `alpha` branch activates (`∂elu/∂G(K) = -0.05 * exp(-0.02) ≈ -0.049`). Now `∂loss/∂a = 1 - 0.049*(1 - 0.9) ≈ +0.995 > 0` (**pushes `a` down toward `0`**) while `∂loss/∂b = -0.049*(1 - 0.7) ≈ -0.015 < 0` (**pushes `b` up toward `1`**), reaching the counterexample `(0, 1)`.

## 5. Three likely viva questions and answers

1. **Why can't we use the hard step penalty (`c` if `G(K) < q`, else `0`) from Eq. (23) directly with gradient descent?**
   Because a piecewise-constant penalty has zero derivative almost everywhere and an undefined jump at `G(K) = q`, providing no gradient signal to guide parameters into the feasible region `G(K) >= q` or hold them there while minimizing `G(φ)`.

2. **Why does Eq. (24) use a large `β = 10` below `q` and a small non-zero `α = 0.05` above `q`?**
   When `G(K) < q`, large `β = 10` overwhelms `G(φ) ∈ [0, 1]` so the optimizer prioritizes satisfying the knowledge base first. When `G(K) > q`, small `α = 0.05` keeps a gentle non-zero pressure maintaining `G(K)` near `1.0` without overpowering the `∂G(φ)/∂a = +1` term that seeks a counterexample (`a -> 0`).

3. **If Option 2 fails to find a counterexample (`G*(K) >= q` and `G*(φ) >= q`), is that a formal mathematical proof that `K ⊨_q φ`?**
   No. As `SPEC.md` §5 and Paper Sec. 3.4 explain, refutation via gradient descent is a heuristic non-convex search: failing to find a counterexample only means the consequence is **assumed to hold**, not formally proved across all groundings.
