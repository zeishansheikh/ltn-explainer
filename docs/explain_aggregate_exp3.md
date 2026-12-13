# Explaining `experiments/aggregate_exp3.py`

## 1. What this module does
[`experiments/aggregate_exp3.py`](../experiments/aggregate_exp3.py) loads all 15 `run_*.json` logs across the nine Experiment 3 settings (`ltn_schedule`, `ltn_const1`, `ltn_const2`, `ltn_nonstable`, and `baseline` at 3,000 and/or 30,000 pairs), handles `NaN` divergence and stuck runs without dropping runs, computes all-15 and best-10 summary tables (`results/exp3/summary.csv`, `results/exp3/summary.md`), renders five diagnostic PNG plots under `results/exp3/plots/`, and selects `checkpoints/digit_cnn_best.pt` for the Streamlit UI.

## 2. Why this aggregation protocol matters
- **No silent dropping of failures**: In the paper (Sec. 4.4), roughly 1 in 5 runs gets stuck at initialization, and without Stable Product projections (`eps = 0`), gradients explode/vanish to `NaN`. Reporting both all-15 and best-10 makes selection transparent.
- **No test-set selection leakage**: The paper reports the average of the best 10 of 15 runs without specifying the ranking criterion. Primary Best-10 ranks by a **training metric** (`train_sat` descending for LTN; `train_loss` ascending for baseline), while a secondary "optimistic" Best-10 column ranks by `test_add_acc` for comparison.
- **NaN-safe statistics**: When `ltn_nonstable_3000` diverges to `NaN`, logits become `NaN` and `argmax` defaults to digit `0` (`~9.8%` digit accuracy, `~1.0%` addition accuracy). Treating the run as NaN preserves its divergence epoch (`5–12`) and pre-divergence peak accuracy (`87.84%`) separately from final logged accuracy.

## 3. How metrics map to lines of code

| Concept | Code Location | Mechanism |
|---|---|---|
| NaN & divergence detection | `parse_run_json` | Scans `history` in order for the first epoch where `train_sat`, `train_loss`, `test_add_acc`, or `test_digit_acc` is non-finite (`nan_epoch`), then takes max `test_add_acc` strictly before `nan_epoch`. |
| Stuck run definition | `parse_run_json` | Marks `(not is_nan) and final_test_add_acc < 0.50` (`STUCK_ACC_THRESHOLD`). |
| NaN-safe sample mean/std | `safe_mean_std` | Filters `None` and non-finite floats, computes `np.mean` and `np.std(..., ddof=1)` (or `0.0` if `n < 2`). |
| Primary vs Optimistic Best-10 | `select_best_k` | Filters out `is_nan`, sorts either by training metric (`final_train_sat` desc for LTN; `final_train_loss` asc for baseline) or by `final_test_add_acc` desc, and takes top 10. |
| Device sensitivity breakdown | `write_summary_md` | Splits `ltn_schedule_30000` by `r.device` (`cpu` `n=13` vs `cuda` `n=2`) with an explicit small-sample caveat. |
| UI checkpoint selection | `select_ui_checkpoint` | Chooses the non-NaN `ltn_schedule_3000` run with highest `final_train_sat` (`seed=8`, `0.695097`) and copies `checkpoints/ltn_schedule_3000_seed_8.pt` to `checkpoints/digit_cnn_best.pt`. |

## 4. Tiny worked example (Primary vs Optimistic Best-10)
Suppose `ltn_schedule_3000` had only 3 seeds:
- `seed=0`: `train_sat = 0.6845`, `test_add_acc = 0.9474`
- `seed=8`: `train_sat = 0.6951`, `test_add_acc = 0.9365`
- `seed=10`: `train_sat = 0.4896`, `test_add_acc = 0.7385`
1. **Primary selection** (by `train_sat` descending) ranks `seed=8 > seed=0 > seed=10`, so `seed=8` is chosen for `checkpoints/digit_cnn_best.pt` without peeking at the test set.
2. **Optimistic selection** (by `test_add_acc` descending) ranks `seed=0 > seed=8 > seed=10`, which can slightly inflate test accuracy (`94.12%` vs `93.80%` across the real 15 runs).

## 5. Three likely viva questions and answers

1. **Why did we select `checkpoints/digit_cnn_best.pt` (`seed=8`) by `train_sat` instead of `seed=0` (`test_add_acc = 94.74%`)?**
   Selecting a model checkpoint or top-10 subset using test accuracy leaks the test set into model selection. Choosing by final training satisfiability (`train_sat = 0.6951` for `seed=8`) uses only the training objective and still achieves `93.65%` addition accuracy and `96.64%` digit accuracy on held-out test data.

2. **Why does `ltn_nonstable_3000` show `test_digit_acc = 9.80%` and `test_add_acc = 0.99%` after diverging to `NaN` instead of `NaN` accuracy?**
   In PyTorch, `torch.argmax(tensor([nan, nan, ...]))` returns index `0`. Because `~9.80%` of MNIST test images have label `0` and `~0.99%` of random test pairs satisfy `0 + 0 = 0`, the collapsed NaN network trivially predicts class `0` for every image rather than crashing accuracy evaluation.

3. **Why does `ltn_const2` have many stuck runs (`7/15` at 3,000 pairs, `6/15` at 30,000 pairs) while `ltn_const1` has `0/15`?**
   At initialization, digit probabilities are near uniform (`~0.1`). With `p = 1`, `exists_masked` (`A'_1M`) averages over all valid `(d1, d2)` pairs, giving smooth exploratory gradients to every valid hypothesis; with `p = 2` from epoch 1, `A'_2M` amplifies whichever random pair happens to be slightly larger initially, locking almost half the seeds into degenerate local optima (such as predicting a single digit class).
