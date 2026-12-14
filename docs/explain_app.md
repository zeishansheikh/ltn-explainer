# Explaining `app/` (Streamlit Explainability UI)

## 1. What this module does
The [`app/`](../app/) package implements an offline, CPU-only **Streamlit UI** for exploring every Logic Tensor Networks experiment and tracing any formal query step-by-step:
- [`app/backend.py`](../app/backend.py): Pure-Python loading (`torch.load(..., map_location="cpu", weights_only=True)`), Smokers query tracing, nested HTML `<details>` trace rendering, Graphviz DOT generation, plain-English template walk-throughs, and guarded digit-addition pair inspection.
- [`app/ui_shared.py`](../app/ui_shared.py): Cached resource loaders (`@st.cache_resource`) and shared sidebar (paper reference + trace legend).
- [`app/app.py`](../app/app.py) and [`app/pages/`](../app/pages/): Six pages — Home, Knowledge Base (E2), Query & Trace (E2), Training & Results (E1/E2/E3), Digit Addition Demo (E3), and Reasoning by Refutation (E4).

## 2. Why `app/backend.py` is separated from Streamlit pages
Separating pure-Python evaluation and trace-formatting logic into `app/backend.py` lets unit tests (`tests/test_app_smoke.py`) run queries, inspect traces, and verify `weights_only=True` checkpoint loading directly without starting a Streamlit server, while keeping the UI pages clean and declarative.

## 3. How UI requirements map to lines of code

| Requirement (`PLAN.md §8`, Prompt 9) | Code Location | Mechanism |
|---|---|---|
| Safe CPU offline checkpoint loading | `app/backend.py::load_smokers_artifacts`, `load_digit_cnn` | Calls `torch.load(..., map_location="cpu", weights_only=True)` and loads MNIST with `download=False`. |
| Nested trace tree + Graphviz | `app/backend.py::trace_to_html`, `trace_to_graphviz` | Recursively renders `<details>`/`<summary>` HTML blocks (since `st.expander` cannot nest) and emits a color-coded DOT graph for `st.graphviz_chart`. |
| UI verdict threshold `q` | `app/backend.py::compute_verdict` | Labels `>= q` TRUE, `<= 1 - q` FALSE, else UNCERTAIN (explicitly marked as UI convention, not the paper's). |
| KB links (`[given]` vs learned) | `app/backend.py::collect_trace_kb_links` | Aggregates deduplicated KB facts and rules across trace nodes and marks leaf atoms with/without fixed KB fact matches. |
| Plain-English walk-through | `app/backend.py::explain_trace_plain_english` | Template-based summary describing root quantifier/connective, child values, leaf atoms, and verdict (no LLM). |
| Guarded Digit Addition demo | `app/backend.py::evaluate_digit_addition_pair` | Computes `op_and(px[:, None], py[None, :])`, applies `exists_masked` for `d1 + d2 = n`, and ranks all valid pairs. |

## 4. Tiny worked example (Query verdict & Digit Addition guard)
1. Evaluating `Cancer(b)` in `2_Query_and_Trace` with `q = 0.75` returns `0.0024`. Since `0.0024 <= 1 - 0.75 = 0.25`, `compute_verdict` returns **FALSE**, and `kb_links` lists given fact `(51) ~Cancer(b) [given]` plus rules `(56)` and `(57)`.
2. In `4_Digit_Addition`, if image `x` has `digit(x, 7) = 0.99` and image `y` has `digit(y, 2) = 0.98` with target `n = 9`, the symbolic guard keeps the 10 pairs `(0,9), (1,8), ..., (9,0)`. Pair `(7, 2)` yields `T'_P ≈ 0.9702` while the other 9 valid pairs are near `0`, so `exists_masked` (`p = 6`) evaluates to a high truth value and highlights `(7, 2)`.

## 5. Three likely viva questions and answers

1. **What does the UI trace explain, and what does it NOT explain?**
   The trace explains the **symbolic logic computation**—which predicates, fuzzy operators (`pi0`, `pi1`, `And`, `Implies`, `Forall`, `Exists`), exponents `p`, symbolic guards, and KB facts/rules combined to produce the final truth value. It does **not** explain why a neural network (MLP or CNN) assigned a particular truth probability to a leaf atom from pixels or embeddings.

2. **Why is `weights_only=True` used when loading checkpoints in the UI?**
   Standard `torch.load` uses Python's `pickle`, which can execute arbitrary code if a checkpoint file is untrusted. Passing `weights_only=True` restricts deserialization to tensors and primitive metadata dictionaries, which works cleanly for our saved state dicts (`exp1_binary.pt`, `smokers.pt`, `digit_cnn_best.pt`).

3. **Why did we render the trace tree with HTML `<details>` tags instead of `st.expander`?**
   Streamlit forbids nesting `st.expander` widgets inside one another. Generating recursive HTML `<details>`/`<summary>` blocks via `st.markdown(..., unsafe_allow_html=True)` supports arbitrary formula depth while pairing cleanly with `st.graphviz_chart` and the node-level tensor table inspector.
