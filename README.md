# Logic Tensor Networks (PyTorch Implementation)

Implementation of *Logic Tensor Networks* (Badreddine et al., Artificial Intelligence 2022, [arXiv:2012.13635](https://arxiv.org/abs/2012.13635)) from scratch in PyTorch, with an explainable Streamlit UI.

## Virtual Environment Setup

Requires **Python >= 3.10**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

To reproduce the exact pinned dependency versions used during development:

```bash
pip install -r requirements.lock.txt
```

## Quick Verification (Bootstrap)

```bash
python scripts/download_data.py
pytest
streamlit run app/app.py
```

## Experiment 3 Results (Single-Digit MNIST Addition)

Executed via Google Colab per the student (the place of execution is not logged in the JSON files). All 3,000-pair settings and 13/15 runs of `ltn_schedule_30000` logged `device=cpu` (`torch 2.14.1+cpu`); the other 30,000-pair settings and 2/15 runs of `ltn_schedule_30000` logged `device=cuda` (`torch 2.14.1+cu130`). The GPU model was not logged in the JSON files (the student's Colab runtime selector showed T4). The local development machine is CPU-only (`torch==2.15.0+cpu` in `.venv`), so results can differ slightly between environments. Note that `checkpoints/*.pt` are ignored by git, while `results/` JSON/CSV/MD/PNG outputs are committed.

### Execution Environment Table

| setting | number of runs | device | torch version |
|---|---:|---|---|
| `ltn_schedule_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_const1_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_const2_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_nonstable_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `baseline_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_schedule_30000` | 15 | `cpu` (13), `cuda` (2) | `2.14.1+cpu` (13), `2.14.1+cu130` (2) |
| `ltn_const1_30000` | 15 | `cuda` | `2.14.1+cu130` |
| `ltn_const2_30000` | 15 | `cuda` | `2.14.1+cu130` |
| `baseline_30000` | 15 | `cuda` | `2.14.1+cu130` |

### Summary Table

Re-aggregate from saved JSONs and regenerate plots:

```bash
python experiments/aggregate_exp3.py
```

See [results/exp3/summary.md](results/exp3/summary.md) and [results/exp3/analysis.md](results/exp3/analysis.md) for the full breakdown, including primary (training-metric) vs optimistic (test-metric) Best-10 selection, the non-stable `eps=0` divergence ablation (15/15 NaN), stuck-run analysis (`< 50%`), and the `ltn_schedule_30000` CPU vs CUDA sensitivity check.

| Setting | Pairs | All 15 Test Acc (%) | Best-10 [Train Metric] (%) | Paper (%) | Diff vs Paper (Best-10 / All, pp) |
|---|---:|---|---|---|---|
| `ltn_schedule_3000` | 3000 | 92.47 ± 5.19 | 93.80 ± 0.72 | 93.49 | +0.31 / -1.02 |
| `ltn_const1_3000` | 3000 | 89.66 ± 9.12 | 92.84 ± 0.78 | — | — |
| `ltn_const2_3000` | 3000 | 60.09 ± 32.65 | 78.48 ± 18.91 | — | — |
| `ltn_nonstable_3000` | 3000 | 0.99 ± 0.12 (15/15 NaN) | N/A (all NaN) | — | — |
| `baseline_3000` | 3000 | 85.40 ± 0.69 | 85.68 ± 0.44 | 70.59 | +15.09 / +14.81 |
| `ltn_schedule_30000` | 30000 | 97.16 ± 0.41 | 97.19 ± 0.49 | 98.04 | -0.85 / -0.88 |
| `ltn_const1_30000` | 30000 | 96.92 ± 0.57 | 96.95 ± 0.57 | — | — |
| `ltn_const2_30000` | 30000 | 67.83 ± 37.56 | 90.47 ± 16.14 | — | — |
| `baseline_30000` | 30000 | 96.69 ± 0.42 | 96.77 ± 0.29 | 95.95 | +0.82 / +0.74 |

## Experiment 4 Results (Reasoning by Refutation: `A | B |= A`)

Run with:

```bash
python experiments/exp4_refutation.py
python experiments/exp4_refutation.py --random_init --out results/exp4_random_init
```

- **Paper setup (`a = b = 0` init)**: Option 1 converges to `a = b = 0.999998` (`G(K) = 1.0`, `G(phi) = 1.0`, `assumed_to_hold`); because `a = b = 0` and Adam are deterministic, all 10 Option 1 runs are identical repetitions of one run rather than 10 independent trials. Option 2 (refutation, `q = 0.95, alpha = 0.05, beta = 10`) converges to `a = 0.000000, b = 1.000000` (`G(K) = 1.0`, `G(phi) = 0.0`, `refuted`).
- **Random init ablation (`--random_init`, `a, b ~ U(0, 1)`, seeds `0..9`)**: Option 1 reaches `a = 1.0` on `7/10` seeds (`a_init >= b_init`) and stops at `a = 0.6606–0.7331, b = 1.0` on `3/10` seeds (`b_init > a_init`, incidentally refuting `q = 0.95`), whereas Option 2 converges to `(a = 0.0, b = 1.0)` on all `10/10` seeds.
