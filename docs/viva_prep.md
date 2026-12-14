# Viva Preparation (20 Questions & Answers)

Grounded in our PyTorch implementation (`ltn_mini/`, `experiments/`, `app/`) and observed `results/`.

---

## Part A — Core Questions (`PLAN.md` §12)

1. **What is a predicate in LTN and what does it output?**
   A predicate is a differentiable function (usually a PyTorch neural network ending in `Sigmoid` or `Softmax` indexing) that maps domain tensors to truth degrees in `[0, 1]`. For example, `Smokes(x)` is a 5→8→8→1 MLP with `Sigmoid`, and `digit(x, d)` indexes `softmax(DigitCNN(x))`.

2. **How does a rule become a number? Compute `Smokes → Cancer` for `(0.9, 0.1)` by hand.**
   Sub-formulas are combined element-wise across aligned variable axes (`Value(tensor, free_vars)`) using fuzzy connectives, then reduced across quantified axes with `forall` / `exists`. For `(0.9, 0.1)` using plain Reichenbach implication (`ε = 0`):
   `I_R(0.9, 0.1) = 1 − 0.9 + (0.9)(0.1) = 0.1 + 0.09 = 0.19`.
   (With `ε = 1e-4`, `π0(0.9) = 0.90001`, `π1(0.1) = 0.09999`, giving `0.18998`.)

3. **What is `SatAgg` and why `loss = 1 − SatAgg`?**
   `SatAgg(K)` aggregates the truth values of all axioms `φ ∈ K` into one scalar satisfaction score in `[0, 1]` using `forall(vec, dim=0, p=2.0, eps=1e-4)` (`ltn_mini/sat.py`). Minimizing `loss = 1 − SatAgg` maximizes joint satisfaction of all facts and rules simultaneously via gradient descent.

4. **Why Stable Product? What gradient problems does it fix, and what does it give up?**
   Plain Product (`ε = 0`) has **vanishing gradients** at `And(0, 0)`, `Or(1, 1)`, `Implies(0, 1)` and **exploding gradients** in `Exists([0..0])` and `Forall([1..1])` for `p > 1`. Stable Product applies `π0(a) = (1 − ε)a + ε` and `π1(a) = (1 − ε)a` (`ε = 1e-4`), keeping gradients finite and non-zero everywhere—verified in `tests/test_operators.py`. It gives up the strict mathematical t-norm identity `T(a, 1) = a`, since `T'_P(a, 1) = (1 − ε)a + ε ≠ a` when `a < 1`.

5. **What does the exponent `p` do in `∀` and `∃`?**
   When `p = 1` (and `ε = 0`), both `A'_pME` (`forall`) and `A'_pM` (`exists`) equal the arithmetic mean. Increasing `p` makes `forall` behave like a stricter smooth `min` (penalizing outliers heavily, e.g. `p = 6` for rules 52–53 and `p = 5` at query time) and `exists` behave like a smooth `max` (focusing on the strongest instance).

6. **What is `Diag`? What is a guarded quantifier? Example where `∀x:m(x) φ ≠ ∀x(m→φ)`.**
   `Diag(x1..xh)` binds variables of equal length to **one shared axis** so only matching `i`-th tuples `(x_i, y_i)` are evaluated (`O(B)` instead of `O(B^2)`). A guarded quantifier `Q x : m(x) φ(x)` aggregates only where Boolean mask `m(x)` is `True`, blocking gradients from masked-out entries (`forall_masked` / `exists_masked`). With `m = (0, 1, 1)`, `φ = (0.2, 0.7, 0.8)`, `ε = 0`, `p = 1`: `∀x(m → φ) = (1 + 0.7 + 0.8)/3 = 0.8333`, whereas `∀x:m(x) φ = (0.7 + 0.8)/2 = 0.75` (`tests/test_logic.py`).

7. **In digit addition, how does the CNN learn digits without digit labels?**
   Only `(image_x, image_y, n)` is given. In `∀Diag(x, y, n) ∃d1, d2 [d1 + d2 = n]: digit(x, d1) & digit(y, d2)`, the symbolic guard zeros out all `(d1, d2)` pairs not summing to `n` (`exists_masked`), so **only valid pairs get gradient**. Across thousands of random pairs, only learning the true digit mapping makes `CNN(x)` and `CNN(y)` simultaneously compatible with all observed sums.

8. **Why did the paper use refutation for reasoning? Show the `A ∨ B ⊨ A` example.**
   Querying after learning (Option 1) maximizes `G(K) = a + b − ab` from `a = b = 0`; symmetric gradients `(1 − b, 1 − a)` pull all 10 runs to `(1, 1)` (`G(A) = 1.0`), missing the counterexample. Refutation (Option 2) minimizes `G(A) + elu(α, β(q − G(K)))` (`q=0.95, α=0.05, β=10`), explicitly driving `G(A) → 0` while enforcing `G(K) ≥ q`, converging to `(a = 0, b = 1)` and refuting `A ∨ B ⊨ A`.

9. **What does the UI trace explain, and what does it not?**
   It explains the **symbolic logic computation** (which operators, formulas, exponents `p`, masks, intermediate tensor values, and KB facts/rules produced the final truth value). It does **not** explain why a neural network (MLP or `DigitCNN`) produced a given predicate probability from inputs or pixels.

10. **Limitations of LTN and of your implementation.**
    Datasets are toy-scale; exponents `p` and rule weights are hand-tuned; refutation is heuristic optimization (not a formal proof); no natural-language input; E3 uses best-10-of-15 selection and had a CPU/CUDA device mismatch at 30,000 pairs (`docs/limitations.md`).

---

## Part B — 10 Additional Viva Questions (Code, Hyperparameters & Results)

11. **How does `ltn_mini/logic.py` align axes across binary connectives without manual reshaping?**
    Every evaluated node returns `Value(tensor, free_vars)` where `free_vars` lists axis names (`ltn_mini/logic.py::align_values`). Binary operators take the union of `free_vars`, permute existing variable axes into order, `unsqueeze` missing axes, and `expand` to the broadcast shape.

12. **Why does training pass `trace=None` while querying passes `trace=True`?**
    Tracing allocates Python dictionaries, copies tensors to CPU (`_summarize_value`), and scans `kb_links_for` at every node (`AGENTS.md` rule 10). Setting `trace=None` skips all trace work so training runs at native PyTorch speed.

13. **How did we prove the fast vectorized E3 training path matches `ltn_mini.logic`?**
    `tests/test_digits_equivalence.py` compares `sat_vectorized_from_probs` (`10×10` grid + `exists_masked`) against `sat_generic_from_probs` (parsing and running the full AST formula via `ltn_mini.logic`) on random probability tensors and verifies both forward values and input gradients match within `1e-5`.

14. **Why did all 15 runs of `ltn_nonstable_3000` (`ε = 0`) diverge to `NaN`, and why was `test_digit_acc` exactly `9.80%`?**
    Without `π0`/`π1`, `Exists` and `Forall` hit zero/one corners during training, producing `0/0` or `inf` gradients in `pow(..., 1/p)` between epochs 5 and 12 (median epoch 10; `results/exp3/summary.md`). Once CNN weights turn `NaN`, `torch.argmax` over `NaN` logits returns index `0`, so the model predicts digit `0` on every image—matching MNIST test's `9.80%` frequency of digit `0` (and `0.99%` random `0+0=0` pairs).

15. **Why did `ltn_const2` get stuck in `< 50%` optima on `7/15` (3k) and `6/15` (30k) runs while `ltn_const1` had `0/15` stuck runs?**
    At initialization probabilities are near `0.1`. With `p = 1`, `A'_1M` averages equally across all valid `(d1, d2)` pairs, exploring smoothly (`0/15` stuck, though `train_sat` stays near `0.17`). With `p = 2` from epoch 1, `A'_2M` amplifies whichever random pair happens to be slightly larger early on, trapping ~40–47% of seeds in degenerate solutions (e.g. predicting one digit for everything). Linearly scheduling `p` from `1 → 6` gets both `0/15` stuck runs and high `SatAgg` (`~0.68–0.70`).

16. **How did you avoid test-set leakage in the Best-10-of-15 selection and UI checkpoint choice?**
    The paper does not specify how it ranked the 10 best of 15 runs. Our primary Best-10 column ranks by a **training metric** (`final.train_sat` descending for LTN; `final.train_loss` ascending for baseline), and we also print an explicitly labeled "optimistic" Best-10 ranked by `test_add_acc`. Likewise, `checkpoints/digit_cnn_best.pt` was picked from `ltn_schedule_3000` by highest `train_sat` (`seed=8`, `0.6951`, `test_add_acc=93.65%`) rather than highest `test_add_acc` (`seed=0`, `94.74%`).

17. **Our 3,000-pair baseline got `85.68%` (vs paper `70.59%`), and our 30,000-pair LTN vs baseline difference is `+0.46 pp` (`p = 0.0049`). How do you interpret this?**
    We used a shared-weight Siamese encoder (`MNISTConv × 2`), 15 epochs, fresh random pairs per run, and a linear `p_exists` schedule—differences we did not ablate individually. At 30,000 pairs, although Welch's t-test gives `p = 0.0049`, the comparison is confounded because `ltn_schedule_30000` ran `13/15` on CPU and `2/15` on CUDA whereas `baseline_30000` ran `15/15` on CUDA, so we do not claim a robust advantage at 30k; at 3,000 pairs (`+7.07 pp`, `p = 0.0001`, device-matched CPU) LTN's sample-efficiency win is clear.

18. **Why does `elu_soft_constraint` in E4 use `β = 10` below `q` and `α = 0.05` above `q`?**
    Below `q`, slope `β = 10` dominates `G(φ) ∈ [0, 1]` so the optimizer first satisfies `G(K) ≥ q`. Above `q`, small non-zero `α = 0.05` keeps `G(K)` gently anchored near `1.0` without overpowering `∂G(φ)/∂a = +1`, letting `a` drop to `0` (`tests/test_exp4_refutation.py`).

19. **Why did we add `--random_init` to Experiment 4, and what did it show?**
    With `a = b = 0` and deterministic Adam, Option 1's 10 runs are identical copies of one trajectory (`(0.999998, 0.999998)`). With `a, b ~ U(0, 1)` (`results/exp4_random_init/`), Option 1 still fails to find a counterexample on `7/10` seeds (`a_init >= b_init`) and stops partway (`a = 0.66–0.73`) on `3/10`, whereas Option 2 reaches exact `(0.0, 1.0)` on `10/10` seeds.

20. **Why does the Streamlit app load every `.pt` file with `torch.load(..., weights_only=True)`?**
    `weights_only=True` prevents arbitrary Python `pickle` code execution when deserializing checkpoints, restricting loading to tensors and primitive metadata dictionaries (`app/backend.py`).
