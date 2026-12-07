# Explaining `experiments/exp3_digits.py` and `experiments/exp3_baseline_cnn.py`

## 1. What these modules do
- [`experiments/exp3_digits.py`](../experiments/exp3_digits.py): Implements **Experiment 3 (Single-Digit MNIST Addition)** using LTN (`SPEC.md` Sec. 6 E3, Paper Sec. 4.4). Given pairs of MNIST images `(x, y)` and **only** their sum `n = digit(x) + digit(y)` (never individual digit labels!), it trains a `DigitCNN` (`MNISTConv -> Dense(84, elu) -> Dense(10) -> softmax`) to satisfy:
  `∀Diag(x, y, n) ∃d1, d2 [d1 + d2 = n]: digit(x, d1) ∧ digit(y, d2)`
- [`experiments/exp3_baseline_cnn.py`](../experiments/exp3_baseline_cnn.py): Implements the **Siamese CNN baseline** (`MNISTConv x 2 -> Dense(84, elu) -> Dense(19)`) trained with standard `CrossEntropyLoss` over the 19 possible sums `{0..18}`.
- [`tests/test_digits_equivalence.py`](../tests/test_digits_equivalence.py): Proves that the fast vectorized training formula (`sat_vectorized_from_probs`) matches the generic `ltn_mini.logic` AST evaluator (`sat_generic_from_probs`) within `1e-5` in both forward values and gradients.

## 2. How the CNN learns digits without digit labels
During training, the dataset yields `(image_x, image_y, n)`—individual digit labels `d1_true, d2_true` are **never** revealed to the model or loss.
1. For each image `x` and `y` in a mini-batch of size `B`, `DigitCNN` produces 10-way softmax probability vectors `p_x = softmax(CNN(x))` and `p_y = softmax(CNN(y))`.
2. We build the `10 × 10` conjunction table `C[d1, d2] = T'_P(p_x[d1], p_y[d2]) = π0(p_x[d1]) · π0(p_y[d2])`.
3. The symbolic guard `[d1 + d2 = n]` zeroes out every entry `(d1, d2)` whose sum is not `n` (using `exists_masked`). **Only valid `(d1, d2)` pairs keep a path in the PyTorch autograd graph**; invalid pairs receive **zero gradient**.
4. Suppose `n = 3`. Only `(0,3), (1,2), (2,1), (3,0)` survive the guard. Over many random pairs—e.g. seeing image `x` paired with another image summing to `3`, and later summing to `7`—only the true digit assignment `d1` makes `p_x[d1]` consistently compatible with all observed sums, so the CNN discovers the 10 digit classes purely through logical constraints!
5. Why the `p_exists` schedule (`1 -> 6`) matters: at epoch 0 (`p_exists = 1`), `A'_pM` averages equally across all valid `(d1, d2)` pairs so the randomly initialized CNN explores all valid hypotheses; as `p_exists` increases linearly toward `6`, `A'_pM` sharpens into a smooth `max` that commits to the single strongest valid pair. Starting immediately at `p_exists = 2` can prematurely lock onto a wrong random pair (stuck local optimum).

## 3. How the formulas map to lines of code

| Paper / SPEC Formula | Code Location | Explanation |
|---|---|---|
| `MNISTConv` + `Dense(84)* -> Dense(10)` (Table A.3) | `exp3_digits.py::DigitCNN` | `Conv(6,5)* -> MP(2,2) -> Conv(16,5)* -> MP(2,2) -> Dense(100)* -> Dense(84)* -> Dense(10)`. |
| `digit(x, d) = onehot(d)^T softmax(CNN(x))` | `DigitCNN.probs` + `sat_generic_from_probs` | Softmax output vector indexed by digit `d ∈ {0..9}`. |
| Generic `∀Diag(x,y,n) ∃d1,d2 [d1+d2=n]: digit(x,d1)&digit(y,d2)` | `exp3_digits.py::sat_generic_from_probs` | Parses and evaluates the exact formula via `ltn_mini.logic`. |
| Vectorized `10×10` grid + masked `∃` + `∀` | `exp3_digits.py::sat_vectorized_from_probs` | `op_and(px[:,:,None], py[:,None,:])` -> `exists_masked(..., mask, dim=(1,2), p=p_ex)` -> `forall(..., dim=0, p=2)`. |
| `loss = 1 - SatAgg` | `exp3_digits.py::run_single` | Minimizes `1 - sat` with Adam (`lr=0.001`, batch size `32`). |
| Siamese baseline (`MNISTConv × 2 -> Dense(84)* -> Dense(19)`) | `exp3_baseline_cnn.py::SiameseAdditionCNN` | Encodes `x` and `y` with shared `MNISTConvEncoder`, concatenates 200-D features, trains with `CrossEntropyLoss`. |

## 4. Tiny worked example (by hand, `n = 3`)
Suppose for one pair `(x, y)` with sum `n = 3`, the CNN outputs:
- `p_x` puts `0.7` on digit `1` and `0.1` on `0, 2, 3` (small values elsewhere).
- `p_y` puts `0.8` on digit `2` and `0.05` on `0, 1, 3`.
With `ε = 0` and `p_exists = 1`:
1. Guard `d1 + d2 = 3` keeps **4 of the 100 entries**:
   - `(0, 3)`: `0.1 * 0.05 = 0.005`
   - `(1, 2)`: `0.7 * 0.80 = 0.560`
   - `(2, 1)`: `0.1 * 0.05 = 0.005`
   - `(3, 0)`: `0.1 * 0.05 = 0.005`
2. All 96 other pairs (like `(1, 1)` or `(4, 5)`) are masked out and get **0 gradient**.
3. `exists_masked` (`p = 1`) averages the 4 kept entries: `(0.005 + 0.560 + 0.005 + 0.005) / 4 = 0.14375`.
4. With `p_exists = 6`, `A'_6M` becomes `((0.560^6 + 3 * 0.005^6) / 4)^(1/6) ≈ 0.560 * (0.25)^(1/6) ≈ 0.445`, concentrating gradient almost entirely on the dominant consistent pair `(1, 2)`.

## 5. Three likely viva questions and answers

1. **In digit addition, how does the CNN learn single digits if no digit labels are ever given during training?**
   Only the sum `n` is provided, and the guarded quantifier `∃d1, d2 [d1 + d2 = n]` blocks gradients from all `(d1, d2)` pairs whose sum is not `n`. Across thousands of random pairs, each image participates in different sums (`3 + 4 = 7`, `3 + 1 = 4`, etc.), and the only consistent way to maximize `digit(x, d1) ∧ digit(y, d2)` across all pairs is for `CNN(x)` to predict the true digit of `x`.

2. **Why does LTN dramatically outperform the Siamese CNN baseline when training data is small (3,000 pairs)?**
   The Siamese baseline treats addition as 19 unstructured classes (`0..18`) and has to learn from scratch that `(1, 2)` and `(2, 1)` and `(0, 3)` all map to class `3` while keeping digit recognition disentangled. LTN hard-codes the arithmetic rule `d1 + d2 = n` symbolically, so the neural network only needs to learn a 10-class digit recognizer (`DigitCNN`), which generalizes much better from 3,000 pairs (Paper: `93.49%` vs `70.59%`).

3. **Why do we test equivalence between the generic `ltn_mini.logic` path and the vectorized training path?**
   Vectorizing the `10 × 10` grid makes GPU/CPU training fast by running `DigitCNN` once per image instead of `10` times per pair through the general AST interpreter. `tests/test_digits_equivalence.py` guarantees that both compute the exact same mathematical formula (including `pi0`, `pi1`, and `eps`) to within `1e-5` in both values and gradients.
