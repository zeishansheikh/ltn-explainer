# Slides Outline (14 Slides) — Logic Tensor Networks in PyTorch

Follows `PLAN.md` §11 using exact figures and tables from `results/`.

---

### Slide 1 — Title & Motivation: Bridging Neural and Symbolic AI
- **Title:** Logic Tensor Networks: Implementation & Explainable Query UI
- **Problem:** Deep networks are data-hungry and opaque; symbolic logic is brittle to exceptions and raw pixels.
- **Goal:** Implement Badreddine et al. (AIJ 2022, arXiv:2012.13635) from scratch in PyTorch + build an explainable Streamlit UI.

### Slide 2 — The LTN Idea in One Slide
- **Core mapping:** Predicate `P(x)` = neural network outputting `[0, 1]`; Rule = differentiable fuzzy formula; Knowledge Base score = `SatAgg(K)`; Training loss = `1 − SatAgg`.
- **Dual mode:** Train via `loss = 1 − SatAgg`, then evaluate **any** formal query `φ` with a step-by-step trace tree.

### Slide 3 — Real Logic Engine (`ltn_mini`)
- **Named axes (`Value(tensor, free_vars)`):** automatic align + broadcast across variables (`ltn_mini/logic.py`).
- **Diagonal (`Diag(x, y, n)`):** pairs matching `i`-th examples in `O(B)` instead of `O(B^3)`.
- **Guarded quantifiers (`Q x : m(x) φ(x)`):** symbolic mask blocks gradients from invalid items (`0.75` vs `0.8333` implication example).
- **Parser & KB (`parser.py`, `knowledge_base.py`):** formal syntax with domain/arity checking and `trace=None` vs `trace=[]`.

### Slide 4 — Stable Product Operators (`ε = 1e-4`)
- **Why plain Product (`ε = 0`) breaks:** vanishing gradients at `And(0, 0)`, `Or(1, 1)`, `Implies(0, 1)` and exploding gradients at `Exists([0..0])`, `Forall([1..1])`.
- **Stable projections:** `π0(a) = (1 − ε)a + ε`, `π1(a) = (1 − ε)a` (`ltn_mini/operators.py`, `quantifiers.py`), trading strict t-norm identity `T'(a, 1) = a` for finite gradients everywhere.

### Slide 5 — Experiment 1: Binary Classification on `[0, 1]^2`
- **Setup:** 1,000 points (50/50 split), disk radius `0.09`, MLP `A(x)`, 10 seeds × 1,000 epochs.
- **Metrics (`results/exp1/summary.json`):** `97.50 ± 2.68%` train acc, `96.90 ± 2.93%` test acc, `SatAgg` `0.8952` train / `0.8706` test.
- **Visuals:** `results/exp1/accuracy_vs_epoch.png`, `results/exp1/satisfaction_vs_epoch.png`, `results/exp1/predicate_heatmap.png`.
- **Key insight:** Accuracy saturates near 100% long before `SatAgg` finishes climbing.

### Slide 6 — Experiment 2: Smokers-Friends-Cancer Setup
- **Setup:** 14 constants `a..n` in `R^5` (learned `U(0, 1)` embeddings), 3 MLPs (`Smokes`, `Cancer`, `Friends`), facts `(46)–(51)` + rules `(52)–(57)`.
- **Key challenges:** Inconsistent facts (`f, g` smoke without cancer) + missing Cancer facts in Group 2 (`X2 = {i..n}`).
- **Visuals:** `results/exp2/friends_heatmap.png` + `results/exp2/truth_table.csv` (highlighting `f, g` softened values and Group 2 zero-shot inference `Cancer(j)=0.98`, `Cancer(n)=0.97`).

### Slide 7 — Experiment 2: Learning Curves & Queries (`φ1`, `φ2`)
- **Results (`results/exp2/summary.json`, `seed=3`):** `SatAgg` `0.5331 → 0.8031`; `φ1 = ∀p(Cancer(p)→Smokes(p))` rises `0.7490 → 0.9713`; `φ2 = ∀p,q((Cancer(p)∨Cancer(q))→Friends(p,q))` drops `0.5801 → 0.2167`.
- **Visuals:** `results/exp2/sat_vs_epoch.png`, `results/exp2/queries_vs_epoch.png`, `results/exp2/embeddings_pca.png`.

### Slide 8 — Experiment 3: Single-Digit Addition Without Digit Labels
- **Axiom:** `∀Diag(x, y, n) ∃d1, d2 [d1 + d2 = n]: digit(x, d1) ∧ digit(y, d2)`.
- **How `DigitCNN` learns digits:** Only sum `n` is given; the symbolic guard sends gradient **only** through valid `(d1, d2)` pairs.
- **Equivalence check:** `tests/test_digits_equivalence.py` proves vectorized `10×10` grid matches generic `ltn_mini.logic` AST within `1e-5`.

### Slide 9 — Experiment 3: Results vs Siamese Baseline & Paper
- **Table (`results/exp3/summary.md`):**
  - 3,000 pairs (`15/15 cpu`): LTN schedule `93.80 ± 0.72%` best-10 (`92.47 ± 5.19%` all-15, `96.81%` best-10 digit acc) vs Baseline `85.68 ± 0.44%` best-10 (`85.40 ± 0.69%` all-15); Paper: `93.49%` vs `70.59%`. Welch `p = 0.0001`.
  - 30,000 pairs (`13/15 cpu, 2/15 cuda` vs `15/15 cuda`): LTN schedule `97.19 ± 0.49%` best-10 (`97.16%` all-15) vs Baseline `96.77 ± 0.29%` (`96.69%` all-15); Paper: `98.04%` vs `95.95%`.
- **Visuals:** `results/exp3/plots/accuracy_vs_epoch.png`, `results/exp3/plots/final_accuracy_bars.png`.

### Slide 10 — Experiment 3: Exponent Schedule & Stability Ablations
- **Schedule vs `const1` vs `const2`:** `const1` avoids stuck runs (`0/15`) but keeps `SatAgg` low (`0.165–0.173`); `const2` traps `7/15` (3k) and `6/15` (30k) runs in `<50%` optima; linear `1→6` schedule achieves `0/15` stuck runs and high `SatAgg` (`~0.68–0.70`).
- **Non-stable ablation (`eps = 0`):** `15/15` runs diverge to `NaN` between epochs 5–12 (median 10) after peaking at `87.84%`.
- **Visuals:** `results/exp3/plots/satisfaction_vs_epoch.png`, `results/exp3/plots/stuck_runs.png`, `results/exp3/plots/stable_vs_nonstable_ablation.png`.

### Slide 11 — Experiment 4: Reasoning by Refutation (`A ∨ B ⊨ A`)
- **Option 1 (Query after learning):** All 10 runs from `a=b=0` climb symmetrically to `(1, 1)` (`G(φ)=1.0`), missing the counterexample.
- **Option 2 (Refutation):** `G(φ) + elu(α, β(q − G(K)))` (`q=0.95, α=0.05, β=10`) finds `(a=0, b=1)` (`G(K)=1.0, G(φ)=0.0`), refuting `A∨B ⊨ A`.
- **Ablation (`results/exp4_random_init/`):** Even from random `U(0, 1)` init, Option 1 misses on `7/10` seeds while Option 2 finds `(0, 1)` on `10/10` seeds.
- **Visuals:** `results/exp4/loss_and_sat_vs_epoch.png`, `results/exp4/trajectory_2d.png`.

### Slide 12 — Explainable Streamlit UI Demo
- **6 offline CPU pages (`streamlit run app/app.py`, `weights_only=True`):** Home, Knowledge Base, Query & Trace (nested `<details>` + Graphviz + plain-English walk-through + KB links), Training & Results, Digit Addition Demo, Refutation (E4).
- **Live demo highlights:** `phi1`, `Cancer(b)`, and MNIST guarded pair table.

### Slide 13 — Limitations & Honest Caveats
- Toy-scale datasets; hand-set `p` exponents and equal rule weights; heuristic refutation (cannot prove entailment); UI trace explains **logic**, not neural activations; no natural-language parsing; best-10-of-15 selection bias; E3 30k CPU/CUDA device mismatch (`13/15` CPU vs `15/15` CUDA).
- Reference: `docs/limitations.md`.

### Slide 14 — Summary & Future Work
- **Delivered:** Clean PyTorch `ltn_mini` library, 28 passing tests, E1–E4 reproductions + ablations, and interactive trace UI.
- **Future work:** Multi-digit addition (E5) & clustering (E6), learned axiom weights, device-matched GPU benchmarks, and neural saliency integration alongside the logic trace.
