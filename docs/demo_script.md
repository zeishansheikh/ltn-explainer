# Live Demo Script (5–7 Minutes)

**Pre-flight check (2 minutes before demo):**
```bash
cd /home/zeeshan/Downloads/KRR
source .venv/bin/activate
pytest -q                                  # Expect: 28 passed
streamlit run app/app.py
```
Keep a terminal tab open for fallback (`scripts/demo_trace.py`).

---

## 0:00 – 0:45 | Page 1: Home (`app/app.py`)
- **Open:** Home page (`http://localhost:8501`).
- **Say:**
  - *"Our project implements Logic Tensor Networks in PyTorch from scratch. The core idea is: a predicate is a neural network returning `[0, 1]`, a rule is a differentiable fuzzy formula, and training minimizes `1 - SatAgg`."*
  - Point to the sidebar legend ("How to read the trace") and the disclaimer: *"Importantly, the trace explains the symbolic logic evaluation, not why a neural network assigned a particular atom value."*

## 0:45 – 1:45 | Page 2: Knowledge Base (`1_Knowledge_Base`)
- **Click:** `Knowledge Base` in the sidebar.
- **Say:**
  - *"This is the Smokers-Friends-Cancer Knowledge Base: 14 people, learnable `R^5` embeddings, and 3 predicate MLPs. Notice `SatAgg` rose from `0.5331` before training to `0.8031` after."*
  - Filter by `rule` and point to rule `(56) forall x: Smokes(x) -> Cancer(x)` (`After ≈ 0.696`) and facts for `f` (`Smokes(f) ≈ 0.90`, `~Cancer(f) ≈ 0.90`).
  - *"Because person `f` smokes without cancer, the KB is inconsistent—LTN softens those truth values instead of collapsing like crisp logic."*

## 1:45 – 3:30 | Page 3: Query & Trace (`2_Query_and_Trace`)
- **Click:** `Query & Trace` in the sidebar.
- **Action 1 (Query `phi1`):** Keep default `forall p: Cancer(p) -> Smokes(p)` (`p = 5.0`, `q = 0.75`).
  - **Point out:** Final value **`0.9713` (`TRUE`)**, the **Plain-English Walk-Through**, **KB Links** (`[given]` facts vs `[learned]` atoms), the nested `<details>` **Trace Tree**, and the **Graphviz diagram**.
- **Action 2 (False query):** Type `Cancer(b)` and press Enter.
  - **Point out:** Value **`0.0024` (`FALSE`)** and KB link `(51) ~Cancer(b) [given]`.
- **Action 3 (Builder + friendly error):**
  - Briefly open **Optional Query Builder** to show assembling `forall x: Smokes(x) -> Cancer(x)` (`0.4559`, `UNCERTAIN`).
  - Type `UnknownPred(a)` to show the friendly parse error + syntax example (no Python traceback), then restore `Smokes(a)` (`0.9991`, `TRUE`).

## 3:30 – 4:45 | Page 4: Digit Addition Demo (`4_Digit_Addition`)
- **Click:** `Digit Addition` in the sidebar.
- **Say:**
  - *"Here we load `checkpoints/digit_cnn_best.pt` (`ltn_schedule_3000`, `seed=8`, selected by training satisfaction). During training the CNN never saw a single digit label—only the sum `d1 + d2 = n`."*
- **Action:** Click **Random pair** (or set indices e.g. `3` and `2`), show the two MNIST images and 10-way probability bars, keep target sum `n = pred_d1 + pred_d2`, then change `n` to a wrong sum (e.g. `n + 1`) to show the truth value drop.
- **Point out:** The guarded table showing only the valid `(d1, d2)` pairs with `d1 + d2 = n` (the green highlighted row is the top contributor), while the remaining pairs receive zero gradient.

## 4:45 – 5:45 | Page 5 & 6: Refutation (`5_Refutation_E4`) & Results (`3_Training_and_Results`)
- **Click:** `Refutation (E4)`.
  - **Say:** *"To test `A | B |= A`, standard training (Option 1) gets stuck at `(1, 1)` and misses the counterexample. Refutation (Option 2) uses an ELU soft constraint to find `(a=0, b=1)` and refute entailment."* Point to `trajectory_2d.png`.
- **Click:** `Training & Results` -> `Exp 3` tab.
  - **Say:** *"At 3,000 pairs LTN reaches `93.80%` (best-10 by train sat) vs `85.68%` baseline, matching the paper's `93.49%`. We also show the non-stable `eps=0` ablation (`15/15` NaN) and constant `p=2` stuck runs (`7/15` at 3k)."*

## 5:45 – 6:15 | Wrap-up
- Summarize: 28 automated tests pass, offline CPU reproducible, honest limitations documented. Invite viva questions.

---

## Fallback Plan (If Something Breaks Live)
1. **Streamlit fails to start or port 8501 is busy:**
   - Run `streamlit run app/app.py --server.port 8502` or show the console trace directly via `python scripts/demo_trace.py`.
2. **Graphviz fails to render in browser:**
   - Use the nested HTML `<details>` trace tree and the **Inspect Individual Trace Node & Tensor Table** expander right above it.
3. **`checkpoints/digit_cnn_best.pt` or `data/MNIST` missing on a fresh machine:**
   - Show `results/exp3/summary.md` and `results/exp3/plots/` on the **Training & Results** page (no checkpoint needed), or run `python scripts/download_data.py` if internet is available.
4. **Live query typo causes `ParseError`:**
   - Use the built-in **Example queries** dropdown + **Load selected example** button.
