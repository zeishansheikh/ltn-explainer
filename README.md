# Logic Tensor Networks (PyTorch Implementation & Explainable UI)

PyTorch implementation from scratch of *Logic Tensor Networks* (Badreddine, d'Avila Garcez, Serafini, Spranger; *Artificial Intelligence* 303, 2022, [arXiv:2012.13635](https://arxiv.org/abs/2012.13635)), paired with a trace engine and an offline CPU-only **Streamlit UI** that explains every query step-by-step.

In one line: **predicate = neural network, rule = differentiable fuzzy truth value in `[0, 1]`, training loss = `1 − SatAgg`**.

---

## 1. Installation & Bootstrap

Requires **Python ≥ 3.10**.

`requirements.txt` is the general install across CPU or GPU environments:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.lock.txt` records the exact CPU-only environment of the author (`torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`) and requires PyTorch's CPU wheel index:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock.txt
```

Download MNIST into `data/` (gitignored) and run the full test suite (the two UI checkpoints `checkpoints/smokers.pt` and `checkpoints/digit_cnn_best.pt` are committed, so all 28 tests pass directly after downloading MNIST):

```bash
python scripts/download_data.py
pytest
```

Verify the console trace tree demo:

```bash
python scripts/demo_trace.py
```

---

## 2. Launching the Explainable Streamlit UI

The Streamlit app runs **offline on CPU** using saved experiment outputs under `results/` and model weights loaded with `torch.load(..., weights_only=True)` under `checkpoints/`:

```bash
streamlit run app/app.py
```

Pages included:
1. **Home** (`app/app.py`): LTN overview, page links, and the scope disclaimer (*the trace explains the logic, not why the neural network produced a given predicate value*).
2. **Knowledge Base** (`app/pages/1_Knowledge_Base.py`): All Smokers-Friends-Cancer axioms (`fact` / `rule`), `Before` / `After` satisfaction colored by value, and total `SatAgg`.
3. **Query & Trace** (`app/pages/2_Query_and_Trace.py`): Formal query input, example selector, dropdown Query Builder, query `forall p` & verdict threshold `q`, plain-English walk-through, KB links (`[given]` vs `[learned]`), nested HTML `<details>` trace tree, node/tensor inspector, and Graphviz diagram.
4. **Training & Results** (`app/pages/3_Training_and_Results.py`): Experiment 1, 2, and 3 curves, tables, paper comparisons, and analysis.
5. **Digit Addition Demo** (`app/pages/4_Digit_Addition.py`): Offline MNIST test pair picker, CNN digit probability bars (`checkpoints/digit_cnn_best.pt`), and guarded `exists d1, d2 [d1 + d2 = n]` pair contributions.
6. **Refutation (E4)** (`app/pages/5_Refutation_E4.py`): Option 1 vs Option 2 side-by-side results, plots, and `--random_init` ablation.

---

## 3. Running the Experiments

### Experiment 1 — Binary Classification (`[0, 1]^2`)
```bash
# Quick smoke test (~seconds: 100 epochs, 2 runs)
python experiments/exp1_binary.py --quick

# Full run (1000 points, 1000 epochs, 10 seeds)
python experiments/exp1_binary.py
```

### Experiment 2 — Smokers-Friends-Cancer (Main UI Demo)
```bash
# Quick smoke test (100 epochs, 1 run; note: overwrites checkpoints/smokers.pt)
python experiments/exp2_smokers.py --quick

# Full run (1000 epochs, default seed=3; writes 1000-epoch checkpoints/smokers.pt and results/exp2/*)
python experiments/exp2_smokers.py
```

### Experiment 3 — Single-Digit MNIST Addition (LTN vs Siamese Baseline)
```bash
# Local 1-epoch smoke tests (~1 min on CPU)
python experiments/exp3_digits.py --smoke
python experiments/exp3_baseline_cnn.py --smoke
```

The full 15-seed study across all 9 settings (`ltn_schedule`, `ltn_const1`, `ltn_const2` at 3,000 and 30,000 pairs; `baseline` at 3,000 and 30,000 pairs; and `ltn_nonstable` with `eps=0` at 3,000 pairs) was executed via Google Colab using the runner script in [kaggle/exp3_kaggle_run.py](kaggle/exp3_kaggle_run.py). The exact workflow and notebook cells in [kaggle/README_KAGGLE.md](kaggle/README_KAGGLE.md) work identically on Google Colab or Kaggle.

Re-aggregate all saved run JSONs under `results/exp3/`, regenerate all CSV/Markdown tables and PNG plots, and re-select `checkpoints/digit_cnn_best.pt`:

```bash
python experiments/aggregate_exp3.py
```

### Experiment 4 — Reasoning by Refutation (`A | B |= A`)
```bash
# Quick smoke test only (500 epochs, 2 runs — does NOT reach G(K) >= 0.95 or the refutation outcome)
python experiments/exp4_refutation.py --quick

# Full paper setup (5000 epochs required to reach refutation; a = b = 0 init, 10 Option-1 runs + Option 2)
python experiments/exp4_refutation.py

# Random-initialization ablation (a, b ~ U(0, 1), 10 seeds)
python experiments/exp4_refutation.py --random_init --out results/exp4_random_init
```

---

## 4. Results Summary (vs. Paper Targets)

### Experiment 1 (`results/exp1/summary.json`, 10 seeds, 1,000 points, 1,000 epochs)
- **Train accuracy:** `97.50% ± 2.68%` (95% CI `±1.92%`)
- **Test accuracy:** `96.90% ± 2.93%` (95% CI `±2.09%`) — the paper's text reports no exact scalar target for E1, showing accuracy rising toward `1` in Fig. 8
- **Train / Test `SatAgg`:** `0.8952 ± 0.0629` / `0.8706 ± 0.0642`

### Experiment 2 (`results/exp2/summary.json`, `seed=3`, 1,000 epochs)
- **`SatAgg` (`seed=3`):** `0.5331` (before) → `0.8031` (after)
- **Query `φ1 = ∀p (Cancer(p) -> Smokes(p))` (`p=5`, `seed=3`):** `0.7490` → `0.9713` (trends toward `1`, matching paper)
- **Query `φ2 = ∀p,q ((Cancer(p) | Cancer(q)) -> Friends(p,q))` (`p=5`, `seed=3`):** `0.5801` → `0.2167` (trends toward `0`, matching paper)
- **Inferred Group 2 (`X2`, no Cancer facts):** smokers `j` (`Cancer=0.9825`) and `n` (`Cancer=0.9671`) are inferred to have cancer, while non-smokers `i, k, l, m` stay at `0.0066–0.0482`.
- **Multi-seed sensitivity (seeds `0–4`, `results/exp2/multi_seed_0_4.csv`):** Because Group 2 non-smokers `{i, k, l, m}` have no `Cancer` facts and rules (56)–(57) only constrain smokers, `φ1` varies from **`0.39` to `0.97`** (`0.3875–0.9713`) across seeds `0–4`. We chose **`seed=3`** for the UI/demo honestly because its `φ1`/`φ2` numbers best matched the paper's `φ1 → 1, φ2 → 0` behavior (even though `seed=0` achieved higher `SatAgg = 0.8244`):

| Seed | Final `SatAgg` | Final `φ1` (`p=5`) | Final `φ2` (`p=5`) |
|---:|---:|---:|---:|
| `0` | 0.8244 | 0.4360 | 0.2190 |
| `1` | 0.7911 | 0.8216 | 0.2067 |
| `2` | 0.8042 | 0.3875 | 0.1669 |
| `3` (UI/demo) | 0.8031 | 0.9713 | 0.2167 |
| `4` | 0.7742 | 0.6691 | 0.1959 |

### Experiment 3 (`results/exp3/summary.md`)

**Execution environment:** Executed via Google Colab per the student (the place of execution is not logged in the JSON files). All 3,000-pair settings and 13/15 runs of `ltn_schedule_30000` logged `device=cpu` (`torch 2.14.1+cpu`); the other 30,000-pair settings and 2/15 runs of `ltn_schedule_30000` logged `device=cuda` (`torch 2.14.1+cu130`). The GPU model was not logged (the student's Colab runtime selector showed T4). The local machine is CPU-only (`torch==2.15.0+cpu`), so results can differ slightly between environments. Training checkpoints (`checkpoints/*.pt`) are gitignored except `checkpoints/smokers.pt` (`8.7K`) and `checkpoints/digit_cnn_best.pt` (`152K`), which are committed alongside `results/` JSON/CSV/MD/PNG files for UI/test reproduction.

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

**Main comparison (`ddof=1`; stuck = non-NaN final `test_add_acc < 50%`):**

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

- **Non-stable ablation (`ltn_nonstable_3000`, `eps=0`):** 15/15 runs diverged to `NaN` between epochs 5 and 12 (median 10.0), after reaching `87.84 ± 12.64%` peak addition accuracy before divergence (`0.99 ± 0.12%` add / `9.80%` digit after `argmax(NaN)=0`).
- **Welch two-sample t-test (all 15 runs, `ltn_schedule` vs `baseline`):**
  - `3,000` pairs (`15/15 cpu` vs `15/15 cpu`): `+7.07 pp`, `t = 5.226`, `df = 14.49`, `p = 0.0001146` (large and device-matched).
  - `30,000` pairs (`13/15 cpu, 2/15 cuda` vs `15/15 cuda`): `+0.46 pp`, `t = 3.058`, `df = 28.00`, `p = 0.004861` (small and confounded by device mismatch; no robust advantage claimed).
- See [results/exp3/summary.md](results/exp3/summary.md) and [results/exp3/analysis.md](results/exp3/analysis.md) for the `ltn_schedule_30000` CPU vs CUDA breakdown and full discussion.

### Experiment 4 (`results/exp4/summary.json`, 5,000 epochs, `q = 0.95`)
- *Note:* `exp4_refutation.py --quick` (500 epochs) stops around `G(K) ≈ 0.68 < 0.95` and does **not** reach the refutation outcome; the full 5,000-epoch run is required.
- **Paper setup (`a = b = 0` init):** Option 1 converges to `a = b = 0.999998` (`G(K) = 1.0`, `G(phi) = 0.999998`, `assumed_to_hold`); because `a = b = 0` and Adam are deterministic, all 10 Option-1 runs are identical repetitions of one run rather than 10 independent trials. Option 2 (refutation, `alpha = 0.05, beta = 10.0`) converges to `a = 0.000000, b = 1.000000` (`G(K) = 1.0`, `G(phi) = 0.0`, `refuted`).
- **Random init ablation (`--random_init`, `a, b ~ U(0, 1)`, seeds `0..9`):** Option 1 reaches `a = 1.0` on `7/10` seeds (`a_init >= b_init`) and stops at `a = 0.6606–0.7331, b = 1.0` on `3/10` seeds (`b_init > a_init`), whereas Option 2 converges to `(a = 0.0, b = 1.0)` on all `10/10` seeds.

---

## 5. Assumptions, Deviations & Limitations

Key decisions logged in [DECISIONS.md](DECISIONS.md):
- `ε = 1e-4` in Stable Product operators (`SPEC.md` §2).
- E1 uses 1,000 points by default (instead of 100, where positives inside radius `0.09` are too sparse; `--n_points 100` flag preserved).
- E2 uses `U(0, 1)` embedding initialization, `u < v` in axiom (47) (resolving a contradiction with `F` and symmetry (53) in `paper/ltn.pdf` p. 37), and default `--seed 3` because Group 2 non-smokers are under-constrained for `Cancer`.
- E3 uses a linear `p_exists` schedule `1 -> 6` across 15 epochs, interprets "examples = pairs", uses a shared-weight Siamese encoder (`MNISTConv x 2`) for the baseline, defines a stuck run as non-NaN final `test_add_acc < 0.50`, ranks primary Best-10 by a **training** metric (plus a labeled optimistic test-ranked column), and selects `checkpoints/digit_cnn_best.pt` (`ltn_schedule_3000` `seed=8`) by highest final training satisfaction.
- E4 keeps `a, b` in `[0, 1]` via projected clamping after `optimizer.step()` and uses probabilistic sum `Or(..., eps=0.0)` per Paper Eq. (61).
- Verdict threshold `q` in the UI (`>= q` TRUE, `<= 1-q` FALSE, else UNCERTAIN) is our own UI convention.

See [docs/limitations.md](docs/limitations.md) for a full honest discussion of limitations (toy datasets, hand-tuned exponents/weights, heuristic refutation, UI trace scope, no NL queries, stuck runs, selection bias, and CPU/CUDA differences).

---

## 6. Credits & Repository Structure

- **Paper:** Badreddine, d'Avila Garcez, Serafini, Spranger, *Logic Tensor Networks*, Artificial Intelligence 303 (2022), 103649 ([arXiv:2012.13635](https://arxiv.org/abs/2012.13635)).
- All library code, experiments, tests, and UI were written from scratch in PyTorch from `SPEC.md` and `paper/ltn.pdf` (no code copied from the official TensorFlow LTN repository).

```text
KRR/
├── ltn_mini/               # Core PyTorch LTN library (operators, quantifiers, sat, logic, knowledge_base, parser)
├── experiments/            # exp1_binary.py, exp2_smokers.py, exp3_digits.py, exp3_baseline_cnn.py, aggregate_exp3.py, exp4_refutation.py
├── kaggle/                 # make_kaggle_bundle.py, exp3_kaggle_run.py, README_KAGGLE.md (works on Kaggle & Colab)
├── app/                    # Streamlit Explainability UI (app.py, backend.py, ui_shared.py, pages/1..5_*.py)
├── scripts/                # download_data.py, demo_trace.py
├── tests/                  # Unit & smoke tests (28 tests across operators, quantifiers, logic, E3 equiv, E4, UI)
├── docs/                   # Module explainers, slides_outline.md, demo_script.md, viva_prep.md, limitations.md
├── results/                # Saved JSON/CSV/MD tables & PNG plots (exp1..exp4, exp3_smoke, exp4_random_init)
├── checkpoints/            # Saved .pt weights (gitignored; smokers.pt, digit_cnn_best.pt, etc.)
└── data/                   # MNIST dataset (gitignored)
```
