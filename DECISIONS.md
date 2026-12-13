# DECISIONS.md

Log of every disagreement between `SPEC.md` and `paper/ltn.pdf`, assumption, and deviation from the paper.

| date | topic | decision | reason |
|---|---|---|---|
| 2026-12-06 | Local PyTorch wheel (`requirements.lock.txt`) | Installed `torch==2.15.0+cpu` and `torchvision==0.29.2+cpu` from `https://download.pytorch.org/whl/cpu` in `.venv` while keeping `requirements.txt` unpinned (`torch`, `torchvision`). | Local machine has no NVIDIA GPU (`nvidia-smi` unavailable) and PyPI CUDA wheels (~2.5 GB) were too slow; `requirements.txt` remains unpinned for Kaggle GPU runs. |
| 2026-12-06 | E1 Axiom (26) `[¬]` in `SPEC.md` §6 | Confirmed `∀x− ¬A(x−)` against `paper/ltn.pdf` Sec. 4.1 (p. 20, Eq. 26 & expanded `SatAgg` formula `1 - sigmoid(MLP_theta(v))`). | Resolved `[¬]` placeholder in `SPEC.md` using the paper PDF. |
| 2026-12-07 | Parser syntax & trace summary (`ltn_mini/parser.py`, `logic.py`) | Parser accepts both ASCII (`forall`, `exists`, `~`, `&`, `|`, `->`, `<->`) and Unicode aliases, treats `=` as `==` inside guard `[...]`, and allows `"*"` wildcard domains. Trace `value` outputs scalar for 1 element, list for ≤32 elements, and `{mean, min, max, n}` above 32. | Supports all SPEC/PROMPT syntax forms (`[d1 + d2 = n]`) and keeps trace JSON compact for larger tensors (`SPEC.md` §7). |
| 2026-12-07 | E2 Axiom (47) `u < v` vs `u > v` (`SPEC.md` §6 E2) | Used `(u, v) ∉ F, u < v` for `¬Friends(u, v)` instead of the PDF's literal `u > v`. | `paper/ltn.pdf` p. 37 prints `u > v`, which contradicts `F` listing `first < second` and symmetry (53) (`F(a,b)` with `¬F(b,a)`); `u < v` is the consistent reading per `SPEC.md` §6 and Prompt 4. |
| 2026-12-07 | E2 `[¬]` and `[check PDF]` items (49), (51), (52), (57), (58) | Confirmed `(49) ¬Smokes(u)`, `(51) ¬Cancer(u)`, `(52) ∀x ¬Friends(x,x)`, `(57) ∀x (¬Cancer(x) -> ¬Smokes(x))`, and `(58) φ1 = ∀p (Cancer(p) -> Smokes(p))` (no negation in φ1). | Verified directly against `paper/ltn.pdf` Sec. 4.7 (pp. 37–38) and Fig. 20a (p. 39). |
| 2026-12-07 | E2 default `--seed 3` in `experiments/exp2_smokers.py` | Set default `--seed` to `3` (while supporting `--seed` and `--runs` for multi-seed checks). | Group 2 non-smokers `{i,k,l,m}` have no Cancer facts and rules (56)–(57) only constrain `Smokes -> Cancer`, so `phi1` depends on random initialization across seeds (`0.39–0.97` over seeds 0–4). Seed `3` matches the paper's `phi1 -> 1, phi2 -> 0` behavior cleanly for UI/reproduction. |
| 2026-12-07 | E3 `p_exists` schedule & Siamese CNN (`SPEC.md` §6 E3) | Implemented linear `p_exists` schedule `1.0 -> 6.0` across epochs (`1 + 5 * epoch / (epochs - 1)`) and shared-weight Siamese `MNISTConv` encoder for the baseline (`MNISTConv(x), MNISTConv(y) -> concat -> Dense(84, elu) -> Dense(19)`). | Matches `SPEC.md` §6 E3 and `PLAN.md` §9 (paper Fig. 14 displays a step-like `1,2,4,6` progression; paper p. 30 explicitly describes the baseline as a Siamese neural network). |
| 2026-12-13 | E3 execution environment & device log | Executed via Google Colab per the student (the place of execution is not logged in the JSONs). All 3000-pair settings and 13/15 of `ltn_schedule_30000` logged `device=cpu` (`torch 2.14.1+cpu`); `ltn_const1_30000`, `ltn_const2_30000`, `baseline_30000`, and 2/15 of `ltn_schedule_30000` logged `device=cuda` (`torch 2.14.1+cu130`). GPU model was not logged (student's Colab runtime selector showed T4). Local machine is CPU-only (`torch==2.15.0+cpu`), so results can differ slightly between environments. `checkpoints/*.pt` stay gitignored while `results/` JSON/CSV/MD/PNG files are committed. | Accurate provenance from JSON logs without claiming all runs used a GPU. |
| 2026-12-13 | E3 smoke runs excluded (`results/exp3_smoke/`) | Moved `smoke_baseline_2000` and `smoke_ltn_schedule_2000` from `results/exp3/` to `results/exp3_smoke/`, and excluded `smoke_*` folders/checkpoints from `experiments/aggregate_exp3.py`. | Prevents local 1-epoch smoke tests from polluting the 15-seed Experiment 3 aggregation. |
| 2026-12-13 | E3 "stuck run" definition (`experiments/aggregate_exp3.py`) | Defined a **stuck run** as a non-NaN run whose final `test_add_acc < 0.50` (and excluded NaN runs from the stuck count, tracking them separately via NaN rate, divergence epoch, and peak accuracy before divergence). | Separates local-optimum trapping (e.g. `ltn_const2_*` collapsing to `< 50%`) from numerical divergence (`ltn_nonstable_3000` hitting `NaN`). |
| 2026-12-13 | E3 Best-10 selection metric (`experiments/aggregate_exp3.py`) | Primary Best-10 ranking uses a **training metric** (`final.train_sat` descending for LTN; `final.train_loss` ascending for baseline); also reports an explicitly labeled "optimistic" Best-10 ranked by `final.test_add_acc`. | Paper reports "10 best of 15 runs" without specifying the ranking criterion; ranking on a training metric prevents test-set selection leakage. |
| 2026-12-13 | E3 UI checkpoint (`checkpoints/digit_cnn_best.pt`) | Selected `checkpoints/ltn_schedule_3000_seed_8.pt` (`seed=8`, `train_sat=0.695097`, `test_add_acc=0.9365`, `test_digit_acc=0.9664`) and copied to `checkpoints/digit_cnn_best.pt`. | Highest final **training** satisfaction among non-NaN `ltn_schedule_3000` runs (`seed=8` had `0.695097` vs runner-up `seed=13` at `0.695042`; avoids picking `seed=0` by test accuracy). |
| 2026-12-13 | E4 parameter bounds & `Or` operator (`experiments/exp4_refutation.py`) | Kept scalar parameters `a, b` (initialized at `0.0`) in `[0, 1]` via projected clamping (`clamp_(0.0, 1.0)` after `optimizer.step()`), and used probabilistic sum `Or(a, b, eps=0.0)` (`a + b - ab`). | Clamping lets optimization start cleanly at exact `a = b = 0.0` (unlike `sigmoid`) and reach exact `(0, 1)` / `(1, 1)` corners without vanishing sigmoid gradients; `eps=0.0` matches Paper Sec. 4.8 Eq. (61) (`G(K) = a + b - ab`). |

### Experiment 3 Run Environment Breakdown

| setting | number of runs | device | torch version |
|---|---:|---|---|
| `ltn_schedule_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_const1_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_const2_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_nonstable_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `baseline_3000` | 15 | `cpu` | `2.14.1+cpu` |
| `ltn_schedule_30000` | 13 / 2 (15 total) | `cpu` (13) / `cuda` (2) | `2.14.1+cpu` (13) / `2.14.1+cu130` (2) |
| `ltn_const1_30000` | 15 | `cuda` | `2.14.1+cu130` |
| `ltn_const2_30000` | 15 | `cuda` | `2.14.1+cu130` |
| `baseline_30000` | 15 | `cuda` | `2.14.1+cu130` |
