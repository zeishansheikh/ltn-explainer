# PROMPTS.md — Step-by-step prompts for the coding agent (LTN project)

Files you need in the repo root before starting: `PLAN.md`, `SPEC.md`, `PROMPTS.md` (this file).

## Kaise use karna hai (Roman Urdu)

1. Naya folder `ltn-project/` banao, usme teeno files (`PLAN.md`, `SPEC.md`, `PROMPTS.md`) rakho, aur agent ko us folder mein kholo.
2. **Prompt 0 se shuru karo.** Har prompt ko alag alag, ek ek karke agent ko do. Agle prompt par tab jao jab "Gate" (check) pass ho jaye.
3. Har prompt ke baad agent jo files banaye unko khud parho. Agent se kaho "explain this file line by line" agar kuch samajh na aaye. Viva mein tum ne jawab dena hai.
4. Agar agent ka test fail ho to tests mat badalne do. Pehle error paste karke root cause poochho (Appendix A).
5. Kaggle wala hissa Prompt 6 mein hai. Wo script agent banayega, lekin Kaggle par chalana aur results download karna tumhein khud karna hai.
6. Har prompt ke baad `git commit` karwa lo.

---

## Global rules for the agent (Prompt 0 saves these as `AGENTS.md`)

```
PROJECT: Implement the Logic Tensor Networks paper (arXiv 2012.13635) in Python/PyTorch, with a Streamlit UI that explains every query.
READ FIRST, EVERY SESSION: PLAN.md, SPEC.md, AGENTS.md, DECISIONS.md.

1. Use PyTorch only (no TensorFlow, no ltn / LTNtorch packages). Do not copy code from the official LTN repository or any other LTN implementation. Write everything from SPEC.md and the paper.
2. SPEC.md is the source of truth for formulas and hyperparameters. If SPEC.md and paper/ltn.pdf disagree, the PDF wins. Log every disagreement, assumption and deviation in DECISIONS.md (date, what, why).
3. Never edit or weaken a test to make it pass. If a test seems wrong, stop and explain why, with evidence from the PDF.
4. Work one prompt at a time. Do not start the next milestone. When done, print a "GATE REPORT": what was built, commands to verify, test output, open questions.
5. Fix random seeds (python, numpy, torch) in every experiment; log the seed in the results file.
6. Every public function has type hints and a short docstring that cites the SPEC section or paper equation.
7. Keep code simple and readable. Prefer clarity over cleverness. Student must be able to explain it.
8. After each milestone, write docs/explain_<module>.md: what the module does, why, how the formulas map to lines of code, a tiny worked example, and 3 likely viva questions with answers.
9. If something in the task is ambiguous, ask ONE concise question or pick the most reasonable option, log it in DECISIONS.md, and continue.
10. Training code must run with trace disabled (trace=None); tracing is for queries only.
11. Save results as JSON/CSV and plots as PNG under results/; save model weights under checkpoints/.
12. Commit after each milestone with a clear message.
```

---

## Prompt 0 — Bootstrap (M0)

````
Read PLAN.md and SPEC.md in the repo root.

Do the following:
1. Create the folder structure exactly as in PLAN.md section 5 (empty __init__.py files where needed).
2. Create AGENTS.md with the "Global rules" block from PROMPTS.md (copy the text inside the code block under "Global rules for the agent"). Create an empty DECISIONS.md with a header and a table (date | topic | decision | reason).
3. Create a virtual environment instructions section in README.md and requirements.txt with: torch, torchvision, numpy, pandas, matplotlib, scikit-learn, pytest, streamlit, tqdm. Python >= 3.10. After installing, write the exact versions to requirements.lock.txt.
4. Try to download the paper PDF from https://arxiv.org/pdf/2012.13635 into paper/ltn.pdf. If it fails, tell me clearly so I can place it manually. Do not continue to use the paper until it exists, but continue with other steps.
5. Write scripts/download_data.py that downloads MNIST with torchvision into data/ and prints the train/test sizes (expect 60000 and 10000). Add data/ and checkpoints/*.pt to .gitignore (keep results/ tracked).
6. git init, first commit.
7. Print: python version, torch version, torchvision version, and whether CUDA / MPS is available.

GATE: `python scripts/download_data.py` prints 60000 and 10000; `pytest` runs (0 tests is fine); folder tree matches PLAN.md section 5.
````

---

## Prompt 1 — Operators, quantifiers, unit tests (M1)

````
Read SPEC.md sections 2, 3 and 8 and AGENTS.md.

Implement in PyTorch:
1. ltn_mini/operators.py: pi0, pi1, Not, And, Or, Implies, Iff (stable product, eps parameter default 1e-4; eps=0 must give the plain product configuration). All element-wise and differentiable. Operators take tensors and return tensors of the broadcast shape.
2. ltn_mini/quantifiers.py:
   - forall(x, dim, p=2, eps=1e-4): A'_pME over the given dims.
   - exists(x, dim, p=1, eps=1e-4): A'_pM over the given dims.
   - masked versions: forall_masked / exists_masked(x, mask, dim, ...) implementing guarded quantifiers: aggregate only over entries where mask is True, with the empty semantics (Forall -> 1, Exists -> 0), and no gradient flowing to masked-out entries.
   - Both accept a list of dims (to aggregate over several axes at once).
3. ltn_mini/sat.py: sat_agg(axiom_values: list/tensor, p=2, eps=...) = forall over the vector of axiom values; loss = 1 - sat_agg.
4. tests/test_operators.py and tests/test_quantifiers.py using EXACTLY the numeric vectors in SPEC.md section 8 (tolerance 1e-3 for eps=1e-4 cases, 1e-6 for eps=0). Include:
   - the guarded example: m=(0,1,1), phi=(0.2,0.7,0.8): forall(m->phi)=0.8333 vs guarded=0.75 (Reichenbach, eps=0, p=1);
   - empty mask semantics;
   - gradient tests: for eps=1e-4, torch.autograd gives finite (no NaN/Inf) gradients at And(0,0), Or(1,1), Implies(0,1), Exists([0,0,0]), Forall([1,1,1]);
   - a test showing that with eps=0 the gradient of And at (0,0) is exactly zero (vanishing gradient), and with eps>0 it is not zero (this demonstrates why Stable Product exists).
5. docs/explain_operators.md as in AGENTS.md rule 8.

Run pytest and show the full output.

GATE: all tests pass; no test was altered to fit the code.
````

---

## Prompt 2 — Experiment 1: binary classification (M2)

````
Read SPEC.md section 6 (E1) and AGENTS.md. Use only ltn_mini.operators / quantifiers / sat from Prompt 1 (the full logic.py does not exist yet; compute the two axioms directly on tensors).

Write experiments/exp1_binary.py:
- CLI args: --n_points (default 1000), --epochs (default 1000), --runs (default 10), --seed, --batch_size 64, --out results/exp1.
- Data as in SPEC E1 (50/50 train/test split). Predicate A(x) = sigmoid(MLP) with the MLP from the spec.
- Axioms: forall x+ A(x+), forall x- Not(A(x-)). SatAgg with p=2; loss = 1 - SatAgg on each mini-batch (sample positives and negatives from the batch by mask).
- Log per epoch for train and test: accuracy (threshold 0.5) and satisfaction (SatAgg of the two axioms on the whole split).
- Run 10 seeds, save mean and 95% CI to results/exp1/summary.json, and save plots: accuracy vs epoch, satisfaction vs epoch (train and test), and a scatter/heatmap of A(x) over the unit square. Also save a --quick mode (100 epochs, 2 runs) for smoke testing.
- Write docs/explain_exp1.md.

GATE: `python experiments/exp1_binary.py --quick` finishes in under a minute; the full run shows accuracy close to 1.0 and satisfaction increasing; plots are saved. Report the final numbers.
````

---

## Prompt 3 — logic.py: formula tree, axes, Diag, guards, trace, parser (M3)

````
Read SPEC.md sections 1, 3, 7 and AGENTS.md. This is the core of the project and the basis of the UI.

Implement:
1. ltn_mini/logic.py
   - Value(tensor, free_vars): a tensor with one leading axis per free variable (named axes), as in SPEC section 1.
   - Formula/term node classes: Const, Var, Func, Atom (predicate application), Not, And, Or, Implies, Iff, Forall, Exists. Quantifier nodes accept: list of variables, exponent p, optional guard (a Python mask function over the variable instances, e.g. d1 + d2 == n), and optional Diag.
   - Diag(x1..xh): the listed variables share one axis; all must have the same number of instances; evaluation uses only matching i-th instances.
   - Binary connectives align variables by name (permute + unsqueeze + broadcast) and apply operators element-wise.
   - Guards: boolean mask computed from the instance values (non-differentiable). Masked-out entries must not receive gradient; empty masks follow SPEC semantics.
   - evaluate(env, trace=None): env maps variable names to groundings (tensors with k instances), constants to tensors, predicates to nn.Module/callables returning values in [0,1]. If trace is a list, append records in the format of SPEC section 7 (id, parent, kind, text, operator, formula, params, inputs, free_vars, shape, value summary, guard info, kb_links). With trace=None nothing is recorded and there is no overhead beyond the math.
2. ltn_mini/knowledge_base.py (or inside logic.py): KnowledgeBase class with domains, constants, variables, predicates, axioms (each axiom has: formula, label like "(56)", tag "fact" or "rule", optional per-axiom p for forall). Methods: axiom_values(), sat(), loss(), query(formula, trace=True) returning (Value, trace), and kb_links_for(node) that finds facts/rules sharing the same predicate and constants.
3. ltn_mini/parser.py: a small recursive-descent parser for FORMAL syntax (no natural language). Syntax:
   ```
   forall x, y: (Friends(x,y) & Smokes(x)) -> Smokes(y)
   exists y: Friends(x, y)
   ~Smokes(a)          Smokes(a) | Cancer(a)       A <-> B
   forall x [age(x) > 10]: P(x)                    # guarded
   forall Diag(x,y,n): exists d1,d2 [d1 + d2 = n]: digit(x,d1) & digit(y,d2)
   ```
   Precedence: ~ > & > | > -> > <->; -> is right associative; quantifier scope extends as far right as possible. The parser takes a symbol table (constants, variables with domains, predicates with arity, functions) and reports clear errors (unknown symbol, wrong arity, domain mismatch). It must also pretty-print a parsed formula back to text for the trace.
4. Tests (tests/test_logic.py): 
   - Diag: 10 instances of x and y -> result axis length 10, not 100.
   - Guarded vs implication example from SPEC (0.75 vs 0.8333) through the full logic.py path.
   - Axes: Atom with two free variables returns a 2-D value; Forall over one axis returns 1-D; Exists after Forall order matters (show a case where forall-exists != exists-forall).
   - Parser round-trip: parse(print(parse(s))) == parse(s) for 8 sample formulas; error messages for bad input.
   - Trace: a small query produces a trace whose root value equals the returned value, children ids exist, and kind/operator fields are filled.
5. A demo script scripts/demo_trace.py that builds a tiny KB (3 people, Smokes, Cancer as fixed lookup tables) and prints the trace tree of `forall x: Smokes(x) -> Cancer(x)` in the console, with indentation.
6. docs/explain_logic.md.

GATE: all tests pass (including earlier ones); demo_trace prints a readable tree with operator formulas and values.
````

---

## Prompt 4 — Experiment 2: Smokers-Friends-Cancer (M4)

````
Read SPEC.md section 6 (E2) and AGENTS.md. Use ltn_mini.logic / knowledge_base / parser (so training and the trace share the same code path).

Write experiments/exp2_smokers.py:
- Build the KB exactly as in SPEC E2: 14 constants a..n with learnable R^5 embeddings, predicates Smokes, Friends, Cancer as MLPs on embeddings, axioms (46)-(57) with correct labels, tags ("fact" for 46-51, "rule" for 52-57), per-axiom exponents (p=6 for 52 and 53, p=2 for others), exists with p schedule (1 for epochs < 200, 6 after).
- Where SPEC marks [¬] or [check PDF], read paper/ltn.pdf, implement what the PDF says, and log it in DECISIONS.md. For axiom (47) use u < v as explained in SPEC unless the PDF clearly says otherwise.
- Train 1000 epochs, full batch, Adam lr 0.001, formula aggregator A'_pME p=2. CLI: --epochs, --seed, --runs, --out results/exp2, --quick.
- Every 10 epochs log SatAgg, per-axiom values, and the queries phi1 = forall p: Cancer(p) -> Smokes(p) and phi2 = forall p, q: (Cancer(p) | Cancer(q)) -> Friends(p,q), evaluated with exponent p=5 for forall (use a separate query-time config).
- Save: per-epoch CSV, checkpoint (embeddings + MLPs) to checkpoints/smokers.pt, final tables: Smokes and Cancer truth values per person, 14x14 Friends matrix (as CSV and heatmap), PCA plot of embeddings colored by group, plot of phi1/phi2 over epochs, SatAgg over epochs. Also save "before training" and "after training" values for every axiom to results/exp2/axiom_values.json (needed by the UI).
- Run the final queries through KnowledgeBase.query(..., trace=True) and save two example traces to results/exp2/example_traces.json.
- docs/explain_exp2.md.

GATE: phi1 trends toward 1 and phi2 toward 0 as satisfiability rises (as in the paper); plots and JSON saved; --quick runs in under a minute. Report the final numbers honestly, including anything that differs from the paper.
````

---

## Prompt 5 — Experiment 3: digit addition and baseline, local smoke test (M5)

````
Read SPEC.md section 6 (E3) and AGENTS.md. The heavy runs will be on Kaggle, so write code that runs identically on CPU, CUDA and (if available) MPS and takes the device from an argument.

Write:
1. experiments/exp3_digits.py (LTN):
   - Data: build random pairs of MNIST images with label n = d1 + d2 for a given number of training pairs (30000 or 3000) and a fixed-size test set of pairs (e.g. 10000 pairs; log the size). Pair construction depends on the seed. Digit labels must never be used in training.
   - CNN, digit(x, d) = onehot(d)^T softmax(CNN(x)) exactly as in SPEC.
   - Axiom: forall Diag(x,y,n) exists d1,d2 [d1 + d2 = n]: digit(x,d1) & digit(y,d2); forall A'_pME p=2 outside; exists exponent p_exists configurable: "const1", "const2", or "schedule" (linear 1 -> 6 over training). Batch size 32, Adam lr 0.001, --epochs default 15.
   - Provide two implementations: (a) generic through ltn_mini.logic (slow but reference), (b) a vectorized one for training that computes the full 10x10 grid of conjunctions digit(x,d1)*digit(y,d2) per example, masks it with d1+d2==n, and aggregates with the exists exponent. Write tests/test_digits_equivalence.py proving (a) and (b) agree on a small random batch (random CNN outputs), within 1e-5.
   - Evaluate per epoch: addition accuracy on the test pairs (predict digits as argmax of the CNN for each image and check the sum) and also single-digit accuracy on the MNIST test set (diagnostic only; label usage at evaluation time is fine). Log train satisfaction.
   - Runs: --runs N, --seed_start, saves one JSON per run: results/exp3/{setting}/run_{seed}.json (hyperparameters, per-epoch metrics, final metrics, time, torch version, device), and saves the checkpoint of each run's final CNN to checkpoints/ (name with setting + seed). Skip runs whose JSON already exists (resume support).
2. experiments/exp3_baseline_cnn.py: the Siamese CNN baseline from SPEC (19 output classes, cross-entropy on the sum label), same data, same run protocol, same JSON format.
3. A --smoke flag for both scripts: 2000 training pairs, 1 epoch, 1 run, must finish in about a minute on CPU.
4. docs/explain_exp3.md, including a clear explanation of how the CNN learns digits without digit labels (gradient flows only through valid (d1,d2) pairs).

GATE: equivalence test passes; `python experiments/exp3_digits.py --smoke` and `python experiments/exp3_baseline_cnn.py --smoke` run end to end and write JSON.
````

---

## Prompt 6 — Kaggle bundle and run script (M5/M6)

````
Read PLAN.md section 4 and SPEC.md section 6 (E3).

Create:
1. kaggle/make_kaggle_bundle.py: builds ltn_bundle.zip containing ltn_mini/, experiments/exp3_digits.py, experiments/exp3_baseline_cnn.py, kaggle/exp3_kaggle_run.py, requirements.lock.txt, SPEC.md. No data, no checkpoints. Print the zip size and file list.
2. kaggle/exp3_kaggle_run.py: one entry point that runs the full E3 study and the ablations, with CLI args and sensible defaults:
   - settings: LTN with p_exists in {schedule, const1, const2} for 30000 and 3000 pairs; baseline CNN for 30000 and 3000 pairs; plus an ablation "non-stable operators" (eps=0) for the schedule setting at 3000 pairs.
   - 15 runs per setting by default (seeds 0..14), epochs 15, resume support (skip finished JSON files), per-run progress prints and time estimates, writes everything under /kaggle/working/results/exp3 and /kaggle/working/checkpoints (configurable --out).
   - A --only argument to run a subset (e.g. --only ltn_schedule_3000), so I can split the work over several Kaggle sessions if one times out.
   - First action: print torch version, device, and run a 1-minute smoke test unless --skip_smoke.
   - MNIST: use torchvision download if Internet is on; else accept --mnist_root pointing to a Kaggle input dataset. Fail with a clear message explaining both options.
   - At the end, zip /kaggle/working/results and /kaggle/working/checkpoints into kaggle_outputs.zip.
3. kaggle/README_KAGGLE.md: exact step-by-step instructions for me (a student): create a Kaggle account, create a new Dataset from ltn_bundle.zip, create a new Notebook, add the dataset, turn on GPU (and Internet if MNIST must be downloaded; Kaggle may ask for phone verification), the notebook cells to run (unzip if needed, `python .../exp3_kaggle_run.py --only ...`), how to resume after a timeout, how to download kaggle_outputs.zip, and where to unzip it locally (results/exp3 and checkpoints). Include a troubleshooting section (out-of-memory, MNIST download failure, version mismatch).

GATE: `python kaggle/make_kaggle_bundle.py` creates the zip; `python kaggle/exp3_kaggle_run.py --only ltn_schedule_3000 --runs 1 --epochs 1 --out /tmp/k_test` works locally.

--- AFTER THIS PROMPT, THE STUDENT (NOT THE AGENT) RUNS THE KAGGLE JOB AND DOWNLOADS THE RESULTS ---
````

---

## Prompt 7 — Aggregate Kaggle results, tables and plots (M6)

````
I downloaded the Kaggle results into results/exp3/ and checkpoints/. Read AGENTS.md and SPEC.md section 6 (E3).

Write experiments/aggregate_exp3.py that:
1. Loads all run JSONs per setting.
2. Computes, per setting: number of runs, number of "stuck" runs (define clearly, e.g. final test accuracy < 0.5 for LTN; log the definition), mean ± std over ALL runs, and mean ± std over the 10 BEST runs (paper protocol). Report both, labeled.
3. Writes results/exp3/summary.csv and summary.md, a table comparing LTN (schedule / const1 / const2) vs baseline for 30000 and 3000 pairs, next to the paper's numbers (SPEC E3) with a column "difference from paper".
4. Plots: accuracy vs epoch (mean ± std band) for LTN vs baseline at each data size; satisfaction vs epoch for the three p_exists settings; bar chart of final accuracies; the stable vs non-stable ablation; a plot showing stuck runs.
5. Picks the best LTN checkpoint (by test accuracy) for 3000 pairs and copies it to checkpoints/digit_cnn_best.pt for the UI, and logs which run it is.
6. Writes results/exp3/analysis.md: 10-15 sentences of honest analysis (what matches the paper, what does not, possible reasons, limitations). Do not overclaim.

GATE: summary.md and plots exist; numbers in the table can be traced to JSON files.
````

---

## Prompt 8 — Experiment 4: reasoning by refutation (M7)

````
Read SPEC.md section 6 (E4) and section 5, and AGENTS.md.

Write experiments/exp4_refutation.py:
- Parameters a, b (init 0) as learnable scalars kept in [0,1] (log the method in DECISIONS.md). Or = probabilistic sum (use the plain S_P, eps=0, as the paper's example does; note this in DECISIONS.md).
- Option 1 "querying after learning": 10 runs of Adam on loss = 1 - G(K), 5000 epochs; record where each run ends and G(phi=A). Show that all runs end near a=b=1 and the counterexample is missed.
- Option 2 "refutation": minimize G(phi) + elu(alpha, beta (q - G(K))) with q=0.95, alpha=0.05, beta=10, 5000 epochs; show it converges to a=0, b=1 (or equivalent counterexample) and refutes the consequence. Implement the elu soft constraint as in SPEC section 5 and verify it is differentiable and continuous at G(K)=q (add a unit test).
- Print the decision rule outcome (three cases in SPEC section 5).
- Plots: loss and satisfaction vs epoch for both options; a 2-D plot of the (a, b) trajectories over the G(K) landscape.
- Save results/exp4/summary.json and docs/explain_exp4.md.

GATE: Option 1 misses the counterexample, Option 2 finds it; plots saved.
````

---

## Prompt 9 — Streamlit UI (M8)

````
Read PLAN.md section 8 (UI requirements), SPEC.md section 7 (trace format), and AGENTS.md. The UI must show, for ANY query, what happened, how it happened, and which rules/facts applied. Note: Streamlit expanders cannot be nested, so render the trace tree with nested HTML <details> elements (st.markdown(..., unsafe_allow_html=True)) or an indented tree plus a node selector; additionally show the tree as a diagram with st.graphviz_chart.

Build app/app.py (Streamlit, multipage via app/pages/ or tabs) that loads saved results and checkpoints (use st.cache_resource). Pages:

1. Home: 6-8 lines on what LTN is; the idea "predicate = network, rule = number, loss = 1 - SatAgg"; links to pages; the note "The trace explains the logic, not why the neural network produced a given predicate value."
2. Knowledge Base (Smokers demo): table of all axioms: label, text, tag (fact/rule), exponent p, satisfaction BEFORE and AFTER training (from results/exp2/axiom_values.json), colored by value. Filter by fact/rule. Show total SatAgg.
3. Query & Trace (Smokers demo):
   - Text box for a formal query (see parser syntax) with a dropdown of example queries (including phi1, phi2, `Smokes(a)`, `Friends(a,b)`, `forall x: Smokes(x) -> Cancer(x)`, `exists y: Friends(a, y)`) and a "builder" expander: choose quantifier, variables, predicates, connectives from dropdowns to assemble the text.
   - Controls: forall exponent p for the query (default 5), verdict threshold q (default 0.75). Verdict: >= q "TRUE", <= 1 - q "FALSE", else "UNCERTAIN" (label this as the UI's convention).
   - Output: (a) final value and verdict; (b) the full trace tree: every node shows the sub-formula text, kind, operator and its formula, parameters, input values and output value (summaries + expandable table for tensors), guard info (kept/total); (c) a "Facts and rules involved" panel built from kb_links, marking which were given facts (value fixed by KB) and which are learned values; (d) a one-paragraph plain-English walk-through generated from the trace (template-based, no LLM): "The query is a universal statement. For each person x it computed Smokes(x) -> Cancer(x) using the Reichenbach implication, giving values ..., then aggregated with a smooth minimum (p=5) to 0.xx".
   - Friendly parse errors.
4. Training & Results: curves from results/exp2 (SatAgg, phi1/phi2 over epochs), the Friends heatmap, PCA of embeddings, hyperparameters and seed; E1 plots; E3 summary table and plots (from results/exp3/summary.md/csv), with the paper's numbers shown side by side.
5. Digit Addition demo: choose two MNIST test images (index slider or random); show them; show the CNN's digit probability bars for each; user enters or selects a target sum n; display the guarded evaluation: all valid (d1,d2) pairs, digit(x,d1), digit(y,d2), their conjunction, and the aggregated exists value (with p_exists chosen by the user), plus the final truth value that "x + y = n". Highlight the most contributing pair. Use checkpoints/digit_cnn_best.pt. If the checkpoint is missing, show a clear message pointing to the Kaggle steps.
6. Reasoning by Refutation (E4): the two options side by side with plots from results/exp4 and the explanation of why option 1 fails.

Also: a sidebar with project info and paper reference; a "How to read the trace" legend. Keep the design clean; no external services.

Write tests/test_app_smoke.py that imports the app modules and runs the trace for 3 sample queries without Streamlit running. Add `streamlit run app/app.py` to README.

GATE: the app starts; all pages load with the saved results; 5 different queries (a fact, a rule, a quantified rule, a nested quantifier, and a false statement) produce correct traces; the smoke test passes. Provide screenshots or a description of each page.
````

---

## Prompt 10 — README, docs, slides outline, demo script (M9)

````
Read PLAN.md sections 11-13 and everything in docs/ and results/.

Write:
1. README.md: project summary, installation (venv, pip install -r requirements.txt), how to run each experiment (local quick versions and full), how to run the Kaggle part (link README_KAGGLE.md), how to launch the UI, results tables copied from results/*/summary.md with paper numbers beside ours, assumptions and deviations (from DECISIONS.md), limitations, credits (the paper and, if consulted, the official repo for cross-checking only), repository structure.
2. docs/slides_outline.md: 12-15 slide outline following PLAN.md section 11 with the exact figures/tables from results/ to put on each slide.
3. docs/demo_script.md: a 5-7 minute live demo script: which page to open, which queries to type, what to say at each step, and a fallback plan if something breaks.
4. docs/viva_prep.md: the 10 questions from PLAN.md section 12 with short answers based on OUR implementation and results, plus 10 more likely questions (about the code, hyperparameters, failure cases).
5. docs/limitations.md: honest list (toy datasets, hand-set exponents and rule weights, refutation is heuristic, UI trace explains logic not the neural network, no natural language, stuck runs in E3, selection effect of best-10-of-15).

GATE: a person who has never seen the repo can follow the README to reproduce E1 and E2 and open the UI.
````

---

## Prompt 11 — Final QA (M9)

````
Do a final quality pass. Do not add features.

1. Fresh-clone test: create a new temp folder, copy the repo without data/, checkpoints/ and results/, follow README steps exactly, and report every place where it fails.
2. Run all tests (pytest) and all --quick/--smoke commands. Report failures and fix real bugs (never by editing tests).
3. Check DECISIONS.md is complete: every [¬] / [check PDF] item from SPEC.md is resolved with a note.
4. Compare results/ numbers with the paper's numbers in SPEC.md and list differences honestly in README.
5. Grep the code for TODO/FIXME, unused files, hard-coded absolute paths, and missing seeds.
6. Verify the UI works offline with the saved results.
7. Print a final checklist against PLAN.md section 13 (Definition of done) with PASS/FAIL for each item.
````

---

## Appendix A — When something fails (paste this to the agent)

```
Something failed.
Command: <command>
Error / output: <paste>
What I expected: <one line>
Do NOT edit tests or SPEC yet. First: (1) explain the root cause in plain words, (2) show the evidence (a minimal reproduction or a printed value), (3) propose the smallest fix, (4) apply it, (5) re-run the failing command and the full test suite.
```

## Appendix B — When you do not understand a file

```
Explain <file> to me like I am a 2nd-year AI student. Go function by function. For each function: what it does, which equation/section of the paper it implements, and a tiny numeric example I can verify by hand. Then ask me 3 questions to check I understood.
```

## Appendix C — Quick sanity prompts

```
1. "Show me the three places in the code where the loss 1 - SatAgg is computed and prove they are the same formula."
2. "Run the smokers query `forall x: Smokes(x) -> Cancer(x)` with p=2 and p=10 and explain why the values differ."
3. "Show the guarded quantifier example (0.75 vs 0.8333) running through the full logic.py."
4. "List every assumption we made that is not stated in the paper."
```
