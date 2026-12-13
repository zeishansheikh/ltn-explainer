# Experiment 3 Summary — Single-Digit MNIST Addition (`SPEC.md` §6 E3)

Sample standard deviations use `ddof=1`. Stuck runs are defined as non-NaN runs with final `test_add_acc < 0.50`.

## Main Comparison Table (All 15 Runs vs Best-10 Selection)

Selection note: The paper reports the mean of the best 10 out of 15 runs without specifying the ranking metric. Our **primary** Best-10 column ranks non-NaN runs by a **training metric** (`train_sat` descending for LTN; `train_loss` ascending for Baseline) to avoid test-set leakage. The **optimistic** Best-10 column ranks by final `test_add_acc`.

| Setting | Pairs | Device(s) | Runs | NaN (rate) | Stuck (<50%) | All 15 Test Acc (%) | Best-10 [Train Metric] (%) | Best-10 [Optimistic Test] (%) | Paper (%) | Diff vs Paper (Best-10 / All, pp) | All 15 Digit Acc (%) | All 15 Train Sat |
|---|---:|---|---:|---:|---:|---|---|---|---|---|---|---|
| `ltn_schedule_3000` | 3000 | cpu (15/15) | 15 | 0 (0%) | 0 | 92.47 ± 5.19 | 93.80 ± 0.72 | 94.12 ± 0.43 | 93.49 | +0.31 / -1.02 | 96.12 ± 2.75 | 0.6747 ± 0.0516 |
| `ltn_const1_3000` | 3000 | cpu (15/15) | 15 | 0 (0%) | 0 | 89.66 ± 9.12 | 92.84 ± 0.78 | 93.19 ± 0.52 | — | — | 94.54 ± 5.32 | 0.1651 ± 0.0152 |
| `ltn_const2_3000` | 3000 | cpu (15/15) | 15 | 0 (0%) | 7 | 60.09 ± 32.65 | 78.48 ± 18.91 | 78.48 ± 18.91 | — | — | 51.46 ± 46.01 | 0.2389 ± 0.1392 |
| `ltn_nonstable_3000` | 3000 | cpu (15/15) | 15 | 15 (100%) | 0 | 0.99 ± 0.12 | N/A (all NaN) | N/A (all NaN) | — | — | 9.80 ± 0.00 | — |
| `baseline_3000` | 3000 | cpu (15/15) | 15 | 0 (0%) | 0 | 85.40 ± 0.69 | 85.68 ± 0.44 | 85.80 ± 0.27 | 70.59 | +15.09 / +14.81 | — | — |
| `ltn_schedule_30000` | 30000 | cpu (13/15), cuda (2/15) | 15 | 0 (0%) | 0 | 97.16 ± 0.41 | 97.19 ± 0.49 | 97.37 ± 0.30 | 98.04 | -0.85 / -0.88 | 98.56 ± 0.17 | 0.6991 ± 0.0025 |
| `ltn_const1_30000` | 30000 | cuda (15/15) | 15 | 0 (0%) | 0 | 96.92 ± 0.57 | 96.95 ± 0.57 | 97.25 ± 0.35 | — | — | 98.46 ± 0.25 | 0.1733 ± 0.0006 |
| `ltn_const2_30000` | 30000 | cuda (15/15) | 15 | 0 (0%) | 6 | 67.83 ± 37.56 | 90.47 ± 16.14 | 90.47 ± 16.14 | — | — | 60.62 ± 47.01 | 0.2706 ± 0.1546 |
| `baseline_30000` | 30000 | cuda (15/15) | 15 | 0 (0%) | 0 | 96.69 ± 0.42 | 96.77 ± 0.29 | 96.92 ± 0.21 | 95.95 | +0.82 / +0.74 | — | — |

## Non-Stable Product Ablation (`ltn_nonstable_3000`, `eps = 0`)

- **Divergence rate:** 15/15 (100%) runs diverged to `NaN` during training (`train_sat = NaN`, `train_loss = NaN`).
- **Divergence epoch distribution (first NaN epoch):** min = `5`, median = `10.0`, max = `12`.
- **Final logged accuracy (epoch 15, post-divergence):** addition `0.99 ± 0.12%`, digit `9.80 ± 0.00%` (because `argmax` of `NaN` logits defaults to class `0`, matching ~9.8% digit-0 frequency in MNIST test).
- **Peak test addition accuracy before divergence:** `87.84 ± 12.64%`.

## Device Sensitivity Check (`ltn_schedule_30000`)

`ltn_schedule_30000` mixed `cpu` (`torch 2.14.1+cpu`, seeds 0–12) and `cuda` (`torch 2.14.1+cu130`, seeds 13–14). **Caveat:** `n = 2` CUDA runs is too small for statistical conclusions; main table statistics use all 15 runs.

| Subset | n | Torch Version | Test Add Acc (%) | Test Digit Acc (%) | Final Train Sat |
|---|---:|---|---|---|---|
| All runs | 15 | mixed | 97.16 ± 0.41 | 98.56 ± 0.17 | 0.6991 ± 0.0025 |
| `cpu` only | 13 | `2.14.1+cpu` | 97.21 ± 0.42 | 98.58 ± 0.17 | 0.6993 ± 0.0027 |
| `cuda` only (`n=2` caveat) | 2 | `2.14.1+cu130` | 96.80 ± 0.04 | 98.45 ± 0.02 | 0.6979 ± 0.0005 |

## Welch Two-Sample t-Test (LTN Schedule vs Siamese Baseline, All 15 Runs)

Two-sided Welch's t-test (unequal variances) on final `test_add_acc` across all 15 runs:

| Pairs | LTN Schedule (%) | Baseline (%) | Diff (pp) | Welch t | df | p-value | Caveat |
|---:|---|---|---:|---:|---:|---:|---|
| 3000 | 92.47 ± 5.19 | 85.40 ± 0.69 | +7.07 | 5.226 | 14.49 | 0.0001146 | Device-matched (`15/15 cpu`) |
| 30000 | 97.16 ± 0.41 | 96.69 ± 0.42 | +0.46 | 3.058 | 28.00 | 0.004861 | **Not device-matched** (`13/15 cpu, 2/15 cuda` vs `15/15 cuda`) |
