# SPEC.md — Exact formulas and hyperparameters (from the LTN paper)

Source: Badreddine et al., *Logic Tensor Networks*, arXiv 2012.13635v4. Section and equation numbers refer to that paper.
**Rule:** if this file and `paper/ltn.pdf` disagree, the PDF wins. Log the disagreement in `DECISIONS.md`.
**Note:** the text this spec was prepared from lost the negation symbol (¬) in many places. Places where a negation is expected are marked **[¬]**. Verify them against the PDF.

---

## 1. Real Logic: grounding and shapes (Sec. 2.1–2.2)

- Every symbol is typed by a domain. Constants are tensors. Functions map tensors to tensors. **Predicates map tensors to a number in [0, 1].**
- A **variable** is a *sequence* of k instances (the k examples), not a single value.
- Evaluating a term or formula with free variables `x1..xn` returns a tensor with **one axis per free variable** (sizes `|G(x1)|, ..., |G(xn)|`), plus feature axes for terms (predicates have none, their output is squeezed to a scalar per combination).
- Binary connectives combine two sub-formulas **element-wise over every combination** of instances of their free variables; variables they share are aligned on the same axis (broadcast), others are expanded.
- Quantifiers **aggregate over the axes** of the quantified variables.
- Implementation design (required): each evaluated formula is an object `Value(tensor, free_vars)` where `free_vars` is the ordered list of variable names, one per leading axis. Binary ops align axes by name (permute + unsqueeze/expand), then apply the operator element-wise.

## 2. Stable Product Real Logic (Sec. 2.4, eq. 7–20)

Let `ε` be small (default `1e-4`, configurable; `ε = 0` must reproduce the plain Product configuration).

```
π0(a) = (1 − ε)·a + ε            # maps [0,1] → (0,1]
π1(a) = (1 − ε)·a                # maps [0,1] → [0,1)

Not(a)        = 1 − a
And(a, b)     = π0(a) · π0(b)                          # T'_P
Or(a, b)      = π1(a) + π1(b) − π1(a)·π1(b)            # S'_P
Implies(a, b) = 1 − π0(a) + π0(a)·π1(b)                # I'_R (Reichenbach)
Iff(a, b)     = And(Implies(a,b), Implies(b,a))        # helper, paper uses ↔

Exists (A'_pM,  p ≥ 1):  ( mean_i  π0(a_i)^p )^(1/p)
Forall (A'_pME, p ≥ 1):  1 − ( mean_i (1 − π1(a_i))^p )^(1/p)
```

Intuition: `Forall` is a smooth minimum, `Exists` a smooth maximum; larger `p` is stricter (closer to min/max). With `p = 1`, Forall and Exists are the arithmetic mean (when ε = 0).
Known gradient issues fixed by the projections: And at a=b=0, Or at a=b=1, Implies at a=0,b=1, Exists when Σ aᵢ^p → 0, Forall when Σ(1−aᵢ)^p → 0.
Note (paper says so): the stable conjunction is **not** a t-norm (T'(a,1) ≠ a).

## 3. Quantifiers (Sec. 2.2.3, 2.3)

- `Forall x1..xh (φ)` and `Exists x1..xh (φ)`: apply the aggregator over the axes of `x1..xh`; remaining axes stay.
- **Diag(x1..xh):** quantifies only over the "diagonal": the i-th instance of every variable together. All variables in Diag must have the same number of instances, and they share **one** axis. Example: `∀ Diag(x, y) p(x, y)` with 10 instances of each gives 10 values, not 100.
- **Guarded quantifier** `Q x : m(x) (φ)`: aggregate only over instances where the Boolean mask `m` is true. The mask is symbolic and **non-differentiable**; masked-out instances get no gradient.
  - `∀x : m(x) φ(x)` is **not** the same as `∀x (m(x) → φ(x))`.
  - Worked example (paper): `m = (0,1,1)`, `φ = (0.2, 0.7, 0.8)`, Reichenbach implication (ε = 0), mean aggregator. `∀x (m → φ) = (1 + 0.7 + 0.8)/3 = 0.8333…`; `∀x : m φ = (0.7 + 0.8)/2 = 0.75`.
- **Empty semantics:** if a guarded quantifier has an empty mask, `Forall` returns 1 and `Exists` returns 0.
- Different quantifier orders (`∀x∀y`, `∀y∀x`, `∀xy`) can give different values unless the aggregator is bi-symmetric.

## 4. Knowledge base, satisfiability, learning (Sec. 3)

- A theory is `T = ⟨K, G(·|θ), Θ⟩`: closed formulas `K`, parametric grounding `G`, hypothesis space `Θ`.
- `SatAgg(K, G_θ) = Aggregator over φ ∈ K of G_θ(φ)`. Default aggregator: **Forall (A'_pME) with p = 2** over the vector of axiom values.
- **Learning:** `θ* = argmax_θ SatAgg_{φ∈K} G_θ(φ)`. In practice, mini-batches: `loss = 1 − SatAgg(K, G_{θ, x←B})` with `B` a mini-batch. Optimizer: Adam, learning rate 0.001 (all experiments) unless stated. Optional regularization: `− λ R(θ)`.
- Parameters can be network weights (predicates), embeddings (constants), or function parameters.

## 5. Querying and reasoning (Sec. 3.3–3.4)

Query types: **truth query** (a formula → value in [0,1] or a tensor if free variables), **value query** (a term → tensor), **generalization truth query** (formula on unseen data), **generalization value query**.
Use `p = 5` for ∀ at query time (stricter than training), as the paper does in its querying examples.

**Logical consequence (Def. 6):** `(K,G,Θ) ⊨_q φ` iff for every grounded theory with `SatAgg(K, G_θ) ≥ q` we have `G_θ(φ) ≥ q`, with `0.5 < q < 1`.

**Reasoning option 1, querying after learning:** run optimization several times with objective `argmax SatAgg` and check `G_θ*(φ) ≥ q`. (Weak: may miss counterexamples.)

**Reasoning option 2, refutation (eq. 21–24):** search for a counterexample, i.e. parameters with `G_θ(K) ≥ q` and `G_θ(φ) < q`.
```
G* = argmin over G_θ of  ( G_θ(φ) + elu(α, β·(q − G_θ(K))) )
elu(α, β·x) = β·x            if G_θ(K) ≤ q     (x = q − G_θ(K) ≥ 0)
            = α·(e^x − 1)    otherwise
```
Decision: if `G*(K) < q` → consequence holds; if `G*(K) ≥ q` and `G*(φ) ≥ q` → holds; if `G*(K) ≥ q` and `G*(φ) < q` → does **not** hold (counterexample found). Not a proof; a failed search means "assumed to hold".

## 6. Experiments (Sec. 4, Appendix A)

Common: stable product configuration, Adam lr 0.001, formula aggregator A'_pME p=2, each result is the average over 10 runs with a 95 % confidence interval unless stated.

### E1 — Binary classification (Sec. 4.1)
- Data: points uniform in [0,1]². Positive if `||x − (0.5, 0.5)|| < 0.09`. Paper: 100 points, 50 train / 50 test. **Our default: 1000 points, 50/50 split, option `--n_points 100`.**
- Predicate `A(x) = sigmoid(MLP(x))`; MLP = Dense(16, elu) → Dense(16, elu) → Dense(1).
- Variables: `x+` (positives), `x−` (negatives). Axioms: `∀x+ A(x+)`, `∀x− ¬A(x−)` **[¬]**.
- ∀ uses A'_pME with p = 2. 1000 epochs, batch size 64.
- Log per epoch: accuracy (threshold 0.5) and satisfaction on train and test. Note: accuracy can be 100 % while satisfaction is still < 1.

### E2 — Smokers-Friends-Cancer (Sec. 4.7), main UI demo
- 14 people `a..n`, domain `people`. Groups `X1 = {a..h}`, `X2 = {i..n}`.
- Smokers `S = {a, e, f, g, j, n}` (complete knowledge in both groups).
- Cancer `C = {a, e}` (complete knowledge in X1 only).
- Friendship pairs `F = {(a,b),(a,e),(a,f),(a,g),(b,c),(c,d),(e,f),(g,h),(i,j),(j,m),(k,l),(m,n)}` (complete only if symmetry is assumed).
- Predicates: `Smokes(x)`, `Friends(x,y)`, `Cancer(x)`.
- Grounding: each constant has a learnable embedding in R⁵ (init uniform; **assumption: U(0,1)**). `Smokes`, `Cancer`: sigmoid(MLP(emb)), `Friends`: sigmoid(MLP(concat(emb_x, emb_y))). Each MLP = Dense(8, elu) → Dense(8, elu) → Dense(1).
- Axioms (numbers are the paper's equation numbers):
  - (46) `Friends(u,v)` for `(u,v) ∈ F`
  - (47) `¬Friends(u,v)` for `(u,v) ∉ F`, with `u` vs `v` ordering **[check PDF]**: the extracted text shows `u > v`, but since `F` lists pairs with first < second and rule (53) is symmetry, `u < v` is the consistent reading. Use `u < v` and log the choice.
  - (48) `Smokes(u)` for `u ∈ S`
  - (49) `¬Smokes(u)` for `u ∈ (X1 ∪ X2) \ S`
  - (50) `Cancer(u)` for `u ∈ C`
  - (51) `¬Cancer(u)` for `u ∈ X1 \ C`
  - (52) `∀x ¬Friends(x,x)` **[¬]** (anti-reflexive), ∀ with p = 6
  - (53) `∀x,y (Friends(x,y) → Friends(y,x))` (symmetry), ∀ with p = 6
  - (54) `∀x ∃y Friends(x,y)`
  - (55) `∀x,y ((Friends(x,y) ∧ Smokes(x)) → Smokes(y))`
  - (56) `∀x (Smokes(x) → Cancer(x))`
  - (57) `∀x (¬Cancer(x) → ¬Smokes(x))` **[¬]** (verify in PDF)
- ∀ with p = 2 for all other axioms. ∃ uses A'_pM with p = 1 for the first 200 epochs, p = 6 afterwards. 1000 epochs, full batch.
- Queries logged during training (∀ with p = 5): φ1 = `∀p (Cancer(p) → Smokes(p))` **[verify in PDF]**, φ2 = `∀p,q ((Cancer(p) ∨ Cancer(q)) → Friends(p,q))`. Expected: φ1 trends to true, φ2 trends to false as `SatAgg` rises.
- Paper observations to check: the KB is not strictly satisfiable (e.g. `f` smokes but has no cancer vs rule 56), LTN slightly alters those facts; smoking → cancer is inferred for group 2 even though never stated; PCA of the embeddings is roughly linearly separable for smokes/cancer.
- Save: all predicate values after training (Smokes, Cancer vectors; Friends 14×14 matrix), embeddings, curves, checkpoint.

### E3 — Single-digit addition on MNIST (Sec. 4.4)
- Data: pairs of MNIST images `(x, y)` with label `n = digit(x) + digit(y)`. **Only `n` is used for training; digit labels are never used.** Pairs are randomly formed per run. Training sizes: **30000 and 3000 pairs** (assumption: "examples" = pairs). Test: accuracy of the digit classifier-derived addition on held-out pairs.
- Domains: `images`, `results`, `digits = {0..9}`. Variables: `x, y` (images), `n` (results), `d1, d2` (digits).
- Predicate `digit(x, d) = onehot(d)ᵀ · softmax(CNN(x))`. CNN (MNISTConv): Conv(6, 5, elu) → MaxPool(2,2) → Conv(16, 5, elu) → MaxPool(2,2) → Dense(100, elu) → Dense(84, elu) → Dense(10).
- Axiom: `∀Diag(x, y, n)  ∃d1, d2 : d1 + d2 = n  ( digit(x, d1) ∧ digit(y, d2) )`.
  - The guard `d1 + d2 = n` is symbolic; only the valid `(d1, d2)` pairs get gradient (e.g. n = 3 → (0,3),(3,0),(1,2),(2,1)).
  - Inside: And = stable product conjunction; ∃ = A'_pM with exponent `p_∃`; outer ∀ = A'_pME with p = 2.
- `p_∃` schedule: gradually from 1 to 6 over training (**assumption: linear in epochs**). Also compare constant `p_∃ = 1` and constant `p_∃ = 2` (paper: constant 2 from the start does poorly; constant 1 works but is "just an average").
- Batch size 32, Adam lr 0.001, about 15 epochs (paper plots show epochs 0–15).
- Paper protocol: 15 runs per setting, report the average of the **10 best**. Also report all 15 (mean ± std) because the 10-best rule is a selection. Roughly 1 in 5 runs gets stuck at the initialization.
- **Baseline:** Siamese CNN. Two MNISTConv branches (shared or separate: follow the paper's Table A.3, "MNISTConv × 2") → Dense(84, elu) → Dense(19) → softmax; trained with cross-entropy on the sum label (19 classes). Same data and runs protocol.
- Paper results (test accuracy %, for sanity): 30000 pairs: baseline 95.95, LTN 98.04. 3000 pairs: baseline 70.59, LTN 93.49.
- Optional E5 multi-digit: numbers of two digits each; `∃d1..d4 : 10·d1 + d2 + 10·d3 + d4 = n`; sizes 15000 and 1500 (paper: LTN 95.37 / 88.21, baseline 47.19 / 2.07).
- Efficiency: a vectorized implementation for training is allowed, but a unit test must show it equals the generic `logic.py` evaluation on a small batch.

### E4 — Reasoning by refutation (Sec. 4.8)
- Propositional variables A, B with learnable scalar groundings `a, b` (init `a = b = 0`), values kept in [0,1] (e.g. clamp or sigmoid; log the choice).
- KB: `{A ∨ B}` with Or = probabilistic sum: `G(K) = a + b − ab`. Query φ = `A`. Threshold `q = 0.95`.
- Expected: the true answer is **A∨B ⊭ A** (e.g. `a=0, b=1` is a counterexample).
  - Option 1 (maximize `G(K)`, 10 runs, 5000 epochs): all runs converge to `a = b = 1`; counterexample is missed.
  - Option 2 (refutation, `α = 0.05, β = 10`, 5000 epochs): converges to `a = 0, b = 1` and refutes the consequence.
- Plot loss and satisfaction over epochs for both options.

### Optional experiments (only after M9)
- E6 clustering (Sec. 4.6): synthetic 4 Gaussian clusters (50 points each), axioms: every point in some cluster, every cluster non-empty, close points same cluster, distant points different clusters (guards `th_close = 0.2`, `th_distant = 1.0`), softmax over 4 clusters, ∀ p = 4, ∃ p = 1 then 6 after epoch 100, 1000 epochs. Paper sat ≈ 0.857. Read the PDF for details.
- E7 regression (Sec. 4.5) and multi-label crabs (Sec. 4.3): need external datasets; only if time remains.

## 7. Trace format (our own design, for the UI)

Each evaluation with `trace=True` appends a record to a list; with `trace=None` nothing is recorded (training must not pay this cost).
```
{
  "id": int, "parent": int | null,
  "kind": "atom" | "not" | "and" | "or" | "implies" | "iff" | "forall" | "exists" | "const" | "var" | "func",
  "text": "Smokes(x) -> Cancer(x)",       # human-readable sub-formula
  "operator": "Reichenbach implication (stable)",
  "formula": "1 - π0(a) + π0(a)·π1(b)",
  "params": {"eps": 1e-4, "p": 2},          # when relevant
  "inputs": [ids of child records],
  "free_vars": ["x"],
  "shape": [14],
  "value": number | list | {"mean":..,"min":..,"max":..,"n":..},
  "guard": {"text": "d1 + d2 = 3", "kept": 4, "total": 100} | null,
  "kb_links": {"facts": ["Smokes(a) [given]"], "rules": ["(56) ∀x Smokes(x) → Cancer(x)"]}
}
```
- `kb_links` for an atom: KB facts containing the same predicate and constants, and KB rules containing the same predicate.
- Large value arrays are summarized (mean/min/max/count) plus a stored table the UI can expand.

## 8. Numeric test vectors (ε = 0 unless stated)

| Expression | Expected |
|---|---|
| `Not(0.3)` | 0.7 |
| `And(0.5, 0.4)` | 0.2 |
| `Or(0.5, 0.4)` | 0.7 |
| `Implies(0.9, 0.1)` | 0.19 |
| `Implies(0.9, 0.9)` | 0.91 |
| `Forall([0.2, 0.7, 0.8], p=1)` | 0.5667 (mean) |
| `Exists([0.2, 0.7, 0.8], p=1)` | 0.5667 (mean) |
| `Forall([0, 1], p=2)` | 0.2929 (`1 − √0.5`) |
| `Exists([0, 1], p=2)` | 0.7071 (`√0.5`) |
| `Forall([1, 1], p=2)` | 1.0 |
| Guarded example (§3), Reichenbach ε=0, p=1 | `∀x(m→φ)` = 0.8333, `∀x:m φ` = 0.75 |
| Empty mask | Forall → 1, Exists → 0 |
| With ε = 1e-4: `Implies(0.9, 0.1)` | within 1e-3 of 0.19 |
| Gradients at edges (ε = 1e-4): `And(0,0)`, `Or(1,1)`, `Implies(0,1)`, `Exists([0,0,0])`, `Forall([1,1,1])` | finite, no NaN/Inf |
| Diag: 10 instances of x and y | result axis length 10, not 100 |
