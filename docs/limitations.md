# Limitations & Honest Caveats

This document records the known limitations of Logic Tensor Networks (as formulated in Badreddine et al., 2022) and of our specific PyTorch implementation and experiments.

1. **Toy-scale datasets & scope**
   All four required experiments are small, controlled benchmarks: 1,000 2-D points in `[0, 1]^2` (E1), 14 constants in Smokers-Friends-Cancer (E2), single-digit MNIST image pairs (E3), and 2 scalar propositions (E4). Larger optional tasks (multi-digit addition E5, clustering E6, regression E7) were left out of scope per `PLAN.md`.

2. **Hand-set quantifier exponents and unweighted axioms**
   Universal and existential exponents (`p = 2` for `SatAgg`, `p = 6` for anti-reflexivity/symmetry, `p = 5` for queries, linear `1 → 6` schedule for E3) and uniform axiom weighting are manually configured rather than learned. As shown in E3, small changes in `p` (`const1` vs `const2` vs `schedule`) dramatically alter optimization dynamics.

3. **Refutation is heuristic optimization, not formal proof**
   In E4 (and `SPEC.md` §5), Option 2 searches for a counterexample using gradient descent (`Adam`). Finding `(a = 0, b = 1)` proves `A ∨ B ⊭ A`, **but failing to find a counterexample only means the consequence is "assumed to hold"**—non-convex neural/embedding parameterizations can still hide unvisited counterexamples.

4. **The UI trace explains the logic, not the neural networks**
   Our trace tree (`ltn_mini/logic.py`, `app/pages/2_Query_and_Trace.py`) inspects symbolic composition—operators (`π0`, `π1`, `And`, `Implies`, `Forall`, `Exists`), exponents `p`, symbolic guards, and KB links—down to leaf predicate outputs. It **does not** explain why `DigitCNN` or an MLP assigned a particular truth value from pixels or learned `R^5` embeddings.

5. **Formal syntax only (no natural language)**
   Queries must be written in formal LTN syntax (`forall x: Smokes(x) -> Cancer(x)`) or assembled with the dropdown builder. Translating English questions into logical formulas is outside LTN and outside this project.

6. **Local-optimum "stuck" runs and under-constrained seeds**
   - In E3, starting with `p_exists = 2` (`ltn_const2`) trapped `7/15` runs (3,000 pairs) and `6/15` runs (30,000 pairs) below `50%` test addition accuracy (`results/exp3/summary.md`).
   - In E2, Group 2 non-smokers `{i, k, l, m}` have no `Cancer` facts and rules (56)–(57) only constrain smokers, so `φ1` varies across random seeds (`0.39–0.97` over seeds 0–4; `DECISIONS.md` logs why default `--seed 3` is used).

7. **Best-10-of-15 selection bias**
   Following the paper's E3 protocol of averaging the 10 best out of 15 runs hides tail variance (`ltn_const2_30000` jumps from `67.83%` all-15 to `90.47%` best-10). Moreover, the paper does not state the selection metric; selecting by test accuracy (`94.12%` for `ltn_schedule_3000`) introduces optimistic leakage compared to training-metric selection (`93.80%`).

8. **Device mismatch & cross-environment differences in E3**
   - Logged JSONs show all 3,000-pair settings and `13/15` runs of `ltn_schedule_30000` ran on `cpu` (`torch 2.14.1+cpu`), whereas `ltn_const1_30000`, `ltn_const2_30000`, `baseline_30000`, and `2/15` of `ltn_schedule_30000` ran on `cuda` (`torch 2.14.1+cu130`).
   - Consequently, the 30,000-pair `ltn_schedule` vs `baseline` comparison (`+0.46 pp`, Welch `p = 0.0049`) is **not device-matched**, and CPU vs CUDA floating-point/RNG differences (as well as local `torch 2.15.0+cpu`) prevent assuming exact cross-hardware parity.

9. **Deterministic Option 1 repetitions in E4**
   Under the paper's `a = b = 0` initialization and deterministic `Adam`, all 10 runs of E4 Option 1 follow the exact same trajectory to `(1, 1)` rather than independent trials. Our `--random_init` ablation (`results/exp4_random_init/`) shows Option 1 still misses on `7/10` random initializations (`a_init >= b_init`).
