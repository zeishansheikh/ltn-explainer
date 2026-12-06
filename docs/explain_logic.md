# Explaining `logic.py`, `knowledge_base.py`, and `parser.py`

## 1. What these modules do
- [`ltn_mini/logic.py`](../ltn_mini/logic.py): Defines `Value(tensor, free_vars)`, the Real Logic AST nodes (`Const`, `Var`, `Func`, `Atom`, `Not`, `And`, `Or`, `Implies`, `Iff`, `Forall`, `Exists`, `Diag`, plus guard expressions), axis alignment (`align_values`), and the optional `trace` collector (`SPEC.md` Sec. 1, 3, 7).
- [`ltn_mini/knowledge_base.py`](../ltn_mini/knowledge_base.py): Defines `KnowledgeBase` and `Axiom` to store domains, constants, variables, predicates, functions, and labeled axioms (`"fact"` / `"rule"`), compute `sat()` and `loss()` with `trace=None`, run `query(formula, trace=True)`, and link nodes to related KB facts/rules (`kb_links_for`).
- [`ltn_mini/parser.py`](../ltn_mini/parser.py): Implements a recursive-descent parser and pretty-printer for formal LTN syntax with operator precedence `~ > & > | > -> (right-assoc) > <->`, right-extending quantifier scopes, `Diag(...)`, `[guard]` expressions, and `SymbolTable` validation (unknown symbols, arity, and domain checks).

## 2. Why named axes (`Value`), `Diag`, and `trace=None` matter
In PyTorch, standard tensors only have positional dimensions `(0, 1, 2, ...)`. When evaluating `Friends(x, y) & Smokes(x)`, `Friends(x, y)` has shape `(14, 14)` over `(x, y)`, while `Smokes(x)` has shape `(14,)` over `(x,)`.
- `Value(tensor, free_vars)` attaches variable names to the leading axes so `align_values` can automatically permute, unsqueeze, and broadcast any pair of sub-formulas element-wise over all combinations of their free variables (Paper Eq. 2).
- `Diag(x1, ..., xh)` binds `x1..xh` to a **single shared axis** inside the quantifier body (`diag_aliases`), so only the `K` matching `i`-th tuples are ever constructed instead of a `K^h` tensor (Paper Eq. 4, p. 9).
- Keeping `trace=None` during training avoids allocating trace dicts, formatting strings, or copying tensors to CPU, so training runs at full PyTorch speed (`AGENTS.md` rule 10).

## 3. How formulas map to lines of code

| Paper / SPEC Concept | Code Location | Mechanism |
|---|---|---|
| `Value(tensor, free_vars)` (`SPEC §1`) | `logic.py::Value`, `align_values` | Leading `len(free_vars)` axes are variables; trailing axes are features; `align_values` permutes/unsqueezes/expands to the union of `free_vars`. |
| Connectives over free variables (Eq. 1–2) | `logic.py::Not`, `BinaryOpNode` | Evaluates children, calls `align_values`, and applies `operators.py` element-wise. |
| `Q x1..xh (φ)` (Eq. 3) | `logic.py::QuantifierNode._eval` | Reduces the tensor axes corresponding to `q_axes` via `forall` / `exists`, leaving unquantified axes intact. |
| `Q Diag(x1..xh) (φ)` (Eq. 4) | `logic.py::QuantifierNode._eval` | Maps all variables in `Diag` to a single shared axis name `"Diag(...)"` in `inner_aliases` after checking equal instance counts. |
| Guarded `Q x : m(x) (φ)` (Eq. 6) | `logic.py::_eval_guard`, `_reduce_masked` | Evaluates mask with `torch.no_grad()`, aligns with body, and calls `forall_masked` / `exists_masked`. |
| `SatAgg` & `loss = 1 - SatAgg` (`SPEC §4`) | `knowledge_base.py::KnowledgeBase.sat`, `loss` | Evaluates all axioms with `trace=None` and aggregates via `sat_agg` / `sat_loss`. |
| Trace records (`SPEC §7`) | `logic.py::_record_trace` | When `trace` is a `list`, pre-allocates `id`, links `parent` and child `inputs`, records operator/formula/params/guard/`kb_links`. |

## 4. Tiny worked example (axis alignment & `Diag`)
Suppose `x` has 3 people `[0, 1, 2]` and `y` has 3 people `[0, 1, 2]`:
1. `Smokes(x)` returns `Value(tensor=[0.90, 0.20, 0.85], free_vars=["x"])` (shape `(3,)`).
2. `Friends(x, y)` returns `Value(tensor=M, free_vars=["x", "y"])` (shape `(3, 3)`).
3. Evaluating `Friends(x, y) & Smokes(x)`:
   - `align_values` sees union `["x", "y"]`, unsqueezes `Smokes(x)` at axis 1 to `(3, 1)` and expands to `(3, 3)`.
   - `And` applies `pi0(M) * pi0(Smokes_expanded)` element-wise -> `Value(shape=(3, 3), free_vars=["x", "y"])`.
4. By contrast, `Forall(Diag("x", "y"), Friends(x, y))` aliases both `"x"` and `"y"` to `"Diag(x,y)"`, so `Friends(x, y)` only evaluates the 3 pairs `(0,0), (1,1), (2,2)` (shape `(3,)`, not `(3, 3)`).

## 5. Three likely viva questions and answers

1. **Why does quantifier nesting order (`forall x: exists y` vs `exists y: forall x`) change the result?**
   In general, `A'_pME` (smooth min) and `A'_pM` (smooth max) are not bi-symmetric for `p > 1`. On a `2 x 2` identity matrix `[[1, 0], [0, 1]]` with `p=2, eps=0`, `forall x: exists y: I(x, y)` first takes `exists` over each row `[1, 0]` (`sqrt(0.5) ≈ 0.7071`), then `forall` gives `0.7071`; swapping the order takes `forall` over each column `[1, 0]` (`1 - sqrt(0.5) ≈ 0.2929`), then `exists` gives `0.2929`.

2. **How does `Diag(x, y, n)` avoid building an `O(B^3)` tensor in digit addition?**
   Inside `Forall(Diag(x, y, n), ...)`, all three variables `x`, `y`, and `n` are given the same axis name `"Diag(x,y,n)"` in `diag_aliases`. When `digit(x, d1) & digit(y, d2)` aligns its operands, `"Diag(x,y,n)"` matches on axis 0 element-wise, yielding shape `(B, 10, 10)` instead of `(B, 10, B, 10)`.

3. **Why is `trace=None` enforced during training?**
   Building trace dictionaries extracts `.detach().cpu()` summaries and traverses `kb_links` at every AST node. Disabling tracing (`trace=None`) skips every allocation and CPU sync so the PyTorch autograd graph executes with zero extra overhead.
