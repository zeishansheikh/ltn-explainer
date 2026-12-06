# PLAN.md — Logic Tensor Networks (LTN) Semester Project

**Paper:** Badreddine, d'Avila Garcez, Serafini, Spranger. *Logic Tensor Networks.* Artificial Intelligence 303 (2022), 103649. arXiv: 2012.13635 (v4).
**Student:** Zeeshan (BS AI, COMSATS). **Assigned by:** course instructor.
**Task:** Implement the paper in code (no paper writing) and build a UI that, for any query, shows what happened, how it happened, and which rules/facts were applied.

This file is the single source of truth for scope and structure. `SPEC.md` has the exact formulas and hyperparameters. `PROMPTS.md` has the step-by-step prompts for the coding agent.

---

## 1. What we are building

1. **`ltn_mini`**: our own small LTN library in PyTorch, written from scratch from the paper's formulas (Real Logic, Stable Product configuration, quantifiers, guarded quantifiers, Diag, satisfiability loss).
2. **Experiments** reproducing the paper's key results.
3. **Trace engine**: every formula evaluation can record a step-by-step trace (operator used, inputs, output, KB facts/rules involved).
4. **Streamlit UI** that shows the Knowledge Base, lets the user enter a query, and displays the full trace tree plus training results.
5. **Report material**: README, results tables/graphs, slides outline, demo script.

### Out of scope (be honest in the report)
- Natural-language queries. Queries are formal logic (typed or built from dropdowns). LTN does not translate natural language into logic.
- LLM hallucination control. The paper does not address it.
- Large-scale experiments. The paper's own experiments are small; ours will be too.

## 2. The idea in one paragraph

A **predicate** (e.g. `Smokes(x)`) is a neural network that outputs a number in [0, 1] (how true it is). A **rule** (e.g. `Smokes(x) → Cancer(x)`) is evaluated with fuzzy-logic operators into a number in [0, 1] (how satisfied it is). All facts and rules are aggregated into one **satisfiability** number `SatAgg`. Training minimizes `loss = 1 − SatAgg`, so the networks learn to fit the data **and** obey the rules. After training, any formula, even one not in the KB, can be evaluated as a **query**, giving a truth value in [0, 1].

## 3. Decisions

| Item | Decision | Note |
|---|---|---|
| Language | Python ≥ 3.10 | |
| DL framework | PyTorch only | The paper uses TensorFlow 2; we port it. |
| UI | Streamlit | All-Python. React is optional later. |
| Training heavy runs | **Kaggle** (digit addition, multi-seed, baselines) | Everything else local. |
| Local | library, tests, Exp 1, Exp 2, Exp 4, trace engine, UI | |
| Official LTN repo | Cross-check only, never copy code | Credit it in README if consulted. |
| Reproducibility | Fixed seeds, `requirements.lock.txt`, results saved as JSON | |

## 4. Local vs Kaggle

| Task | Where | Reason |
|---|---|---|
| Unit tests, operators, quantifiers | Local | Fast |
| Exp 1 binary classification | Local | Seconds |
| Exp 2 Smokers-Friends-Cancer | Local | 14 people, tiny MLPs |
| Exp 4 reasoning by refutation (A∨B ⊨ A) | Local | 2 scalar parameters |
| **Exp 3 digit addition (MNIST), 15 runs per setting** | **Kaggle** | CNN + many runs |
| **CNN baseline, ablations (stable on/off, p-schedule)** | **Kaggle** | Many runs |
| UI + trace | Local | Loads checkpoints downloaded from Kaggle |

Kaggle flow: agent builds `ltn_bundle.zip` → user uploads it as a Kaggle Dataset (or clones from GitHub if Internet is on) → runs the generated script → downloads `results/exp3/*` and `checkpoints/*.pt` → puts them in the local repo.

## 5. Folder structure

```
ltn-project/
  PLAN.md  SPEC.md  PROMPTS.md  AGENTS.md  DECISIONS.md  README.md
  requirements.txt  requirements.lock.txt
  paper/ltn.pdf                  # arXiv 2012.13635 (user adds it)
  ltn_mini/
    __init__.py
    operators.py                 # Not, And, Or, Implies (stable product)
    quantifiers.py               # forall, exists, guarded, diag helpers
    logic.py                     # formula tree, axes handling, trace
    parser.py                    # tiny formula parser (formal syntax)
    sat.py                       # SatAgg, loss
  experiments/
    exp1_binary.py
    exp2_smokers.py
    exp3_digits.py               # also runs on Kaggle
    exp3_baseline_cnn.py
    exp4_refutation.py
    optional_*.py
  kaggle/
    make_kaggle_bundle.py
    exp3_kaggle_run.py
    README_KAGGLE.md
  app/
    app.py                       # Streamlit entry
    pages/ ...
  scripts/download_data.py
  tests/
  results/                       # json, csv, png
  checkpoints/                   # .pt files
  data/                          # MNIST (gitignored)
```

## 6. Experiments and target numbers

| ID | Paper section | Required? | What to show | Target / sanity check |
|---|---|---|---|---|
| E1 | 4.1 binary classification | Required | Accuracy and satisfiability rise over epochs | Accuracy → ~1.0 train and test |
| E2 | 4.7 smokers-friends-cancer | Required (main UI demo) | Learned truth values + queries φ1, φ2 | φ1 → true, φ2 → false over training |
| E3 | 4.4 single digit addition | Required | LTN vs CNN baseline, 30000 and 3000 training pairs | Paper: LTN 98.04 / 93.49 %, baseline 95.95 / 70.59 % (test acc.) |
| E4 | 4.8 reasoning (A∨B ⊨ A) | Required (small) | Querying-after-learning misses the counterexample; refutation finds it | Converges to A=0, B=1 |
| E5 | 4.4 multi-digit addition | Optional | 15000 / 1500 pairs | Paper: LTN 95.37 / 88.21 %, baseline 47.19 / 2.07 % |
| E6 | 4.6 clustering | Optional | Constraint-based clustering on synthetic data | Paper: sat ≈ 0.857 |
| E7 | 4.5 regression | Optional | MLP + smooth equality | |
| Ablations | 2.4, appendix C | Required | Stable vs non-stable operators; ∃ exponent p = 1, 2, schedule 1→6 | Report honestly even if results differ |

Report DeepProbLog numbers (97.20 / 92.18) only as quoted reference from the paper, not re-run.

## 7. Milestones and gates

A gate is passed only when the listed check passes. Do not start the next milestone before the gate.

| # | Milestone | Gate (acceptance) | Rough time |
|---|---|---|---|
| M0 | Bootstrap repo, data download, rules files | `python scripts/download_data.py` works; repo tree matches §5 | Day 1 |
| M1 | Operators + quantifiers + unit tests | All tests pass, including numeric vectors in SPEC §8 and no-NaN gradient tests at edge values | Days 2–3 |
| M2 | E1 binary classification | Accuracy and sat curves saved; accuracy ≈ 1.0 | Day 4 |
| M3 | `logic.py` (axes, Diag, guarded) + trace + parser | Trace JSON for a sample query; Diag and guarded tests pass | Week 2 |
| M4 | E2 smokers | φ1/φ2 trends match paper; learned table/plots saved | Week 2 |
| M5 | E3 digits local quick run + Kaggle script | Local 1-epoch smoke test passes; Kaggle bundle builds | Week 3 |
| M6 | Kaggle runs + baselines + ablations | `results/exp3/*.json` downloaded; table with mean ± std | Week 3–4 |
| M7 | E4 refutation | Both reasoning modes plotted | Week 4 |
| M8 | Streamlit UI | All pages work end to end with saved checkpoints | Week 4 |
| M9 | README, slides outline, demo script, final QA | Fresh-clone test: README steps reproduce E1, E2 and launch UI | Week 5 |

Default timeline is 5 weeks. Compress or stretch to the real deadline, but keep the order.

## 8. UI requirements (from instructor)

For any entered query the UI must show **what happened, how, and which rules/facts applied**:

1. **Knowledge Base page:** all facts and rules, each with its satisfaction value (before and after training).
2. **Query page:** input box with formal syntax + examples (and an optional builder). Output:
   - Final truth value and verdict (true / false / uncertain by threshold `q`; this verdict rule is our UI convention, not the paper's).
   - **Trace tree:** each node shows the sub-formula, the operator used with its formula, input values, output value. Quantifier nodes show aggregator, exponent `p`, and the aggregated values (summary + table). Atom nodes show predicate, arguments, value, and whether it was a given KB fact.
   - **KB links:** facts mentioning the same constants and rules mentioning the same predicates are listed as "applied / related".
3. **Training page:** loss/sat/accuracy curves, hyperparameters, seeds.
4. **Digit addition page:** pick two MNIST test images, see CNN digit probabilities, then see the guarded `∃d1,d2` evaluation with all valid pairs and their values.
5. **Refutation page (E4):** querying-after-learning vs refutation.
6. A visible note: *the trace explains the logic, not why the neural network produced a given predicate value.*

## 9. Assumptions and known deviations (copy into README)

- `ε = 1e-4` in Stable Product operators (paper says "arbitrarily small").
- E1 default uses 1000 random points instead of 100 (with 100 points, almost no positives fall inside radius 0.09). Keep `--n_points 100` option.
- Embedding init in E2: uniform U(0,1) (paper says "randomly uniformly").
- Linear schedule for the ∃ exponent from 1 to 6 over training (paper shows a schedule, not the exact form).
- E3 reports both "all runs" and "best 10 of 15 runs" (paper protocol). The latter is a selection step; say so.
- Verdict threshold `q` in the UI is our own convention.
- If `SPEC.md` and `paper/ltn.pdf` disagree, the paper PDF wins; log the difference in `DECISIONS.md`.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Agent invents formulas | `SPEC.md` + unit tests with numeric vectors; agent must not edit tests to make them pass |
| Digit addition stuck in local optimum (~1 in 5 runs per the paper) | Run ≥ 15 seeds, report all and best-10, plot failures |
| NaN/exploding gradients | Stable operators + ε; gradient tests at edge values |
| Kaggle environment mismatch | Same PyTorch version in lock file; smoke test on Kaggle first |
| Student cannot explain code in viva | After each milestone, agent writes `docs/explain_<file>.md`; student reads before moving on |
| Scope creep | Optional experiments only after M9 |

## 11. Report / slides outline

1. Problem: neural nets vs symbolic AI (data hunger, black box vs brittleness).
2. LTN idea: predicates as networks, rules as loss, Real Logic.
3. Implementation: operators, quantifiers, Diag, guarded, stable product, trace engine.
4. Experiments: E1, E2, E3 (+ baseline), E4, ablations.
5. UI demo (screenshots).
6. Limitations: toy-scale datasets, hand-set exponents `p` and rule weights are not learned, refutation is a heuristic search (no proof), no natural-language rules.
7. Future work.

## 12. Viva prep (student must be able to answer)

1. What is a predicate in LTN and what does it output?
2. How does a rule become a number? Compute `Smokes→Cancer` for (0.9, 0.1) by hand.
3. What is `SatAgg` and why `loss = 1 − SatAgg`?
4. Why Stable Product? What gradient problems does it fix, and what does it give up (it is no longer a t-norm)?
5. What does the exponent `p` do in ∀ and ∃?
6. What is Diag? What is a guarded quantifier? Example where `∀x:m(x) φ ≠ ∀x(m→φ)`.
7. In digit addition, how does the CNN learn digits without digit labels?
8. Why did the paper use refutation for reasoning? Show the A∨B ⊨ A example.
9. What does the UI trace explain, and what does it not?
10. Limitations of LTN and of your implementation.

## 13. Definition of done

- Fresh clone + README steps reproduce E1, E2, E4 and launch the UI without errors.
- E3 results table (LTN vs baseline, two data sizes, mean ± std over runs) is in `results/` and the README.
- All unit tests pass.
- `DECISIONS.md` lists every deviation from the paper.
- Student has read the explain docs and can answer §12.
