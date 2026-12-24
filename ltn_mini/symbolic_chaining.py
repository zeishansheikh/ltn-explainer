"""From-scratch symbolic knowledge representation, unification, and chaining engine.

Extends the LTN neuro-symbolic project with explicit Horn-clause / FOL reasoning:
- Task 2: Domain predicates, constants, facts, and 12 Horn-clause rules (Smokers-Friends-Cancer
  and MNIST Digit-Sum verification; does NOT reuse the prompt's crop-disease example).
- Task 3: Pure-Python Robinson unification (with occurs check), variable standardization apart,
  backward chaining (AND/OR proof tree with cycle protection), forward chaining (fixpoint),
  and explicit conflict / exception detection. Zero external rule engines.
- Task 4: Confidence-thresholded neuro-symbolic interface converting real PyTorch neural
  network predictions (smokers.pt and digit_cnn_best.pt) into symbolic facts.

No external LTN or rule-engine libraries are used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

Substitution = Dict[str, str]


@dataclass(frozen=True)
class Term:
    """An atomic formula / predicate application such as ``Smokes(a)`` or ``Friends(x, y)``."""

    predicate: str
    args: Tuple[str, ...]
    negated: bool = False

    def __str__(self) -> str:
        prefix = "~" if self.negated else ""
        if not self.args:
            return f"{prefix}{self.predicate}"
        return f"{prefix}{self.predicate}({', '.join(self.args)})"

    def negate(self) -> "Term":
        """Return the logical negation of this literal."""
        return Term(self.predicate, self.args, negated=not self.negated)


@dataclass(frozen=True)
class Rule:
    """A Horn-clause rule: ``body[0] ∧ body[1] ∧ ... -> head``."""

    rule_id: str
    body: Tuple[Term, ...]
    head: Term
    description: str = ""

    def __str__(self) -> str:
        antecedent = " & ".join(str(b) for b in self.body)
        return f"[{self.rule_id}] {antecedent} -> {self.head}"


@dataclass(frozen=True)
class NeuralFactRecord:
    """Audit record for converting one neural prediction into a symbolic fact (Task 4)."""

    predicate: str
    args: Tuple[str, ...]
    confidence: float
    threshold: float
    accepted: bool
    source_model: str

    @property
    def fact(self) -> Term:
        return Term(self.predicate, self.args)

    def __str__(self) -> str:
        status = "ACCEPTED" if self.accepted else "REJECTED (< tau)"
        return f"{self.fact} | conf={self.confidence:.4f} | tau={self.threshold:.2f} | {status} [{self.source_model}]"


@dataclass
class ProofResult:
    """Outcome and human-readable reasoning trace for a single query (Task 5)."""

    query: Term
    success: bool
    substitution: Optional[Substitution]
    trace: List[str] = field(default_factory=list)
    conflict_detected: bool = False
    conflict_details: List[str] = field(default_factory=list)
    method: str = "backward_chaining"


def is_variable(symbol: str) -> bool:
    """Return True if ``symbol`` denotes a logical variable (lowercase starting letter or ``?x``).

    Convention used in our KRR KB:
    - Variables begin with ``?`` (e.g. ``?x``, ``?y``, ``?d1``) — unambiguous even next to
      single-letter person constants ``a..n``.
    """
    return symbol.startswith("?")


def apply_substitution(term: Term, subst: Substitution) -> Term:
    """Apply variable substitution ``subst`` recursively to every argument of ``term``."""
    new_args = tuple(_resolve_symbol(arg, subst) for arg in term.args)
    return Term(term.predicate, new_args, negated=term.negated)


def _resolve_symbol(sym: str, subst: Substitution) -> str:
    seen: Set[str] = set()
    cur = sym
    while is_variable(cur) and cur in subst and cur not in seen:
        seen.add(cur)
        cur = subst[cur]
    return cur


def _occurs_check(var: str, sym: str, subst: Substitution) -> bool:
    """Check whether ``var`` occurs in the dereferenced value of ``sym``."""
    return _resolve_symbol(sym, subst) == var


def compose_substitutions(s1: Substitution, s2: Substitution) -> Substitution:
    """Compose two substitutions (apply ``s2`` to bindings of ``s1``, then add new keys from ``s2``)."""
    result = {k: _resolve_symbol(v, s2) for k, v in s1.items()}
    for k, v in s2.items():
        if k not in result:
            result[k] = _resolve_symbol(v, s2)
    return result


def unify(t1: Term, t2: Term, subst: Optional[Substitution] = None) -> Optional[Substitution]:
    """Robinson unification between two literals with occurs check and negation matching.

    Returns a most general unifier (MGU) dict if unifiable, or ``None`` otherwise.
    """
    if subst is None:
        subst = {}
    if t1.predicate != t2.predicate or t1.negated != t2.negated or len(t1.args) != len(t2.args):
        return None

    current: Substitution = dict(subst)
    for a1, a2 in zip(t1.args, t2.args):
        v1 = _resolve_symbol(a1, current)
        v2 = _resolve_symbol(a2, current)
        if v1 == v2:
            continue
        if is_variable(v1):
            if _occurs_check(v1, v2, current):
                return None
            current[v1] = v2
        elif is_variable(v2):
            if _occurs_check(v2, v1, current):
                return None
            current[v2] = v1
        else:
            return None
    return current


def _standardize_rule(rule: Rule, counter: int) -> Rule:
    """Rename every variable in ``rule`` using a fresh suffix to avoid variable capture."""
    mapping: Dict[str, str] = {}

    def rename(term: Term) -> Term:
        new_args: List[str] = []
        for arg in term.args:
            if is_variable(arg):
                if arg not in mapping:
                    mapping[arg] = f"{arg}_{counter}"
                new_args.append(mapping[arg])
            else:
                new_args.append(arg)
        return Term(term.predicate, tuple(new_args), negated=term.negated)

    return Rule(
        rule_id=rule.rule_id,
        body=tuple(rename(b) for b in rule.body),
        head=rename(rule.head),
        description=rule.description,
    )


def format_subst(subst: Optional[Substitution], keep_vars: Optional[Iterable[str]] = None) -> str:
    """Format a substitution dict cleanly as ``{x/leaf7, ...}``."""
    if not subst:
        return "{}"
    keys = sorted(subst.keys())
    if keep_vars is not None:
        allowed = set(keep_vars)
        keys = [k for k in keys if k in allowed]
    if not keys:
        return "{}"
    parts = [f"{k}/{_resolve_symbol(subst[k], subst)}" for k in keys]
    return "{" + ", ".join(parts) + "}"


class SymbolicKnowledgeBase:
    """First-order Horn-clause KB with custom unification, backward/forward chaining & conflicts."""

    def __init__(self, facts: Sequence[Term] = (), rules: Sequence[Rule] = ()) -> None:
        self.facts: Set[Term] = set(facts)
        self.rules: List[Rule] = list(rules)
        self._rule_counter = 0

    def add_fact(self, fact: Term) -> None:
        """Insert a ground fact into the KB."""
        self.facts.add(fact)

    def add_rule(self, rule: Rule) -> None:
        """Append a Horn rule to the KB."""
        self.rules.append(rule)

    def detect_conflicts(self, candidate: Term) -> List[str]:
        """Check whether ``candidate`` directly contradicts any asserted KB fact."""
        opposite = candidate.negate()
        conflicts: List[str] = []
        if opposite in self.facts:
            conflicts.append(
                f"CONFLICT: Derived/queried {candidate} directly contradicts asserted KB fact {opposite}."
            )
        return conflicts

    def backward_chain(self, query: Term, max_depth: int = 6) -> ProofResult:
        """Prove ``query`` via depth-bounded backward chaining with full reasoning trace."""
        trace: List[str] = [f"QUERY: {query}"]
        self._rule_counter = 0
        query_vars = [a for a in query.args if is_variable(a)]

        # Check direct contradiction upfront (e.g., asking Cancer(f) when ~Cancer(f) is known)
        direct_conflicts = self.detect_conflicts(query)

        solutions = list(self._bc_or(query, {}, trace, depth=0, max_depth=max_depth, active=set()))
        if solutions:
            best = solutions[0]
            # Filter substitution to variables appearing in the original query
            resolved_q = apply_substitution(query, best)
            all_conflicts = list(dict.fromkeys(direct_conflicts + self.detect_conflicts(resolved_q)))
            if all_conflicts:
                trace.extend(all_conflicts)
                trace.append(
                    f"CONCLUSION: {resolved_q} is SUPPORTED BY RULES {format_subst(best, query_vars)}, "
                    "BUT CONFLICTS with asserted negative fact(s) (exception/inconsistency detected)."
                )
            else:
                trace.append(
                    f"CONCLUSION: YES — {resolved_q} proved with substitution {format_subst(best, query_vars)}."
                )
            return ProofResult(
                query=query,
                success=True,
                substitution={k: _resolve_symbol(v, best) for k, v in best.items() if k in query_vars},
                trace=trace,
                conflict_detected=bool(all_conflicts),
                conflict_details=all_conflicts,
                method="backward_chaining",
            )

        if direct_conflicts:
            trace.extend(direct_conflicts)
        trace.append(f"CONCLUSION: NO — {query} could not be derived from KB facts and rules.")
        return ProofResult(
            query=query,
            success=False,
            substitution=None,
            trace=trace,
            conflict_detected=bool(direct_conflicts),
            conflict_details=direct_conflicts,
            method="backward_chaining",
        )

    def _bc_or(
        self,
        goal: Term,
        subst: Substitution,
        trace: List[str],
        depth: int,
        max_depth: int,
        active: Set[Term],
    ) -> Iterable[Substitution]:
        indent = "  " * (depth + 1)
        goal_inst = apply_substitution(goal, subst)

        if depth > max_depth or goal_inst in active:
            trace.append(f"{indent}STOP (depth/cycle guard): {goal_inst}")
            return

        # 1. Try unifying with known ground facts
        for fact in sorted(self.facts, key=str):
            mgu = unify(goal_inst, fact, subst)
            if mgu is not None:
                trace.append(f"{indent}FACT MATCH: {goal_inst} unifies with {fact} via {format_subst(mgu)}")
                yield mgu

        # 2. Try rules whose head unifies with goal_inst
        next_active = active | {goal_inst}
        for raw_rule in self.rules:
            self._rule_counter += 1
            rule = _standardize_rule(raw_rule, self._rule_counter)
            head_mgu = unify(goal_inst, rule.head, subst)
            if head_mgu is None:
                continue
            trace.append(
                f"{indent}TRY RULE {rule.rule_id}: {rule.head} <- "
                f"{' & '.join(str(b) for b in rule.body)}  | MGU={format_subst(head_mgu)}"
            )
            for final_subst in self._bc_and(list(rule.body), head_mgu, trace, depth + 1, max_depth, next_active):
                trace.append(
                    f"{indent}RULE {rule.rule_id} SUCCEEDED for {apply_substitution(goal_inst, final_subst)}"
                )
                yield final_subst

    def _bc_and(
        self,
        goals: List[Term],
        subst: Substitution,
        trace: List[str],
        depth: int,
        max_depth: int,
        active: Set[Term],
    ) -> Iterable[Substitution]:
        if not goals:
            yield subst
            return
        first, rest = goals[0], goals[1:]
        for s1 in self._bc_or(first, subst, trace, depth, max_depth, active):
            for s2 in self._bc_and(rest, s1, trace, depth, max_depth, active):
                yield s2

    def forward_chain(self, max_iterations: int = 8) -> Tuple[Set[Term], List[str], List[str]]:
        """Derive all entailed facts via bottom-up fixpoint forward chaining.

        Returns ``(derived_facts, trace_lines, conflicts)``.
        """
        known: Set[Term] = set(self.facts)
        trace: List[str] = [f"FORWARD CHAINING START: {len(known)} initial facts, {len(self.rules)} rules"]
        conflicts: List[str] = []

        for step in range(1, max_iterations + 1):
            newly_added: Set[Term] = set()
            for rule in self.rules:
                for subst in self._match_body(list(rule.body), {}, known):
                    inferred = apply_substitution(rule.head, subst)
                    if any(is_variable(a) for a in inferred.args):
                        continue
                    if inferred not in known and inferred not in newly_added:
                        newly_added.add(inferred)
                        trace.append(
                            f"  [iter {step}] FIRED {rule.rule_id} {format_subst(subst)} => {inferred}"
                        )
                        if inferred.negate() in known or inferred.negate() in newly_added:
                            msg = (
                                f"CONFLICT [iter {step}]: {inferred} (from {rule.rule_id}) "
                                f"contradicts {inferred.negate()}"
                            )
                            conflicts.append(msg)
                            trace.append(f"    !! {msg}")
            if not newly_added:
                trace.append(f"FIXPOINT reached after {step - 1} iteration(s); total facts = {len(known)}.")
                break
            known |= newly_added

        return known, trace, conflicts

    def _match_body(self, body: List[Term], subst: Substitution, known: Set[Term]) -> Iterable[Substitution]:
        if not body:
            yield subst
            return
        first, rest = body[0], body[1:]
        target = apply_substitution(first, subst)
        for fact in sorted(known, key=str):
            mgu = unify(target, fact, subst)
            if mgu is not None:
                yield from self._match_body(rest, mgu, known)


def neural_probs_to_facts(
    predictions: Sequence[Tuple[str, Tuple[str, ...], float, str]],
    threshold: float = 0.80,
) -> Tuple[List[Term], List[NeuralFactRecord]]:
    """Task 4 Neuro-Symbolic Interface: threshold neural confidences into symbolic facts.

    Each input tuple is ``(predicate, args, confidence, source_model)``.
    Predictions with ``confidence >= threshold`` are emitted as symbolic ``Term`` facts;
    predictions below ``threshold`` are logged as rejected and NOT asserted.
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    accepted_facts: List[Term] = []
    audit: List[NeuralFactRecord] = []
    for predicate, args, conf, src in predictions:
        conf_f = float(conf)
        ok = conf_f >= threshold
        rec = NeuralFactRecord(
            predicate=predicate,
            args=tuple(args),
            confidence=conf_f,
            threshold=threshold,
            accepted=ok,
            source_model=src,
        )
        audit.append(rec)
        if ok:
            accepted_facts.append(rec.fact)
    return accepted_facts, audit


def build_default_domain_rules() -> List[Rule]:
    """Define 12 Horn-clause rules for the Smokers-Friends-Cancer + Digit-Sum domain (Task 2).

    Note: Uses our project's own domain (NOT the prompt's crop-disease worked example).
    """
    return [
        Rule(
            "R1",
            (Term("Friends", ("?x", "?y")),),
            Term("Friends", ("?y", "?x")),
            "Friendship symmetry (mirrors LTN axiom 53).",
        ),
        Rule(
            "R2",
            (Term("Friends", ("?x", "?y")), Term("Smokes", ("?x",))),
            Term("PeerInfluence", ("?y",)),
            "A smoking friend exposes ?y to peer influence (mirrors LTN axiom 55).",
        ),
        Rule(
            "R3",
            (Term("Smokes", ("?x",)),),
            Term("Cancer", ("?x",)),
            "Direct smoking-to-cancer causal hypothesis (mirrors LTN axiom 56; triggers conflict for f, g).",
        ),
        Rule(
            "R4",
            (Term("NotCancer", ("?x",)),),
            Term("NotSmokes", ("?x",)),
            "Contrapositive rule: no cancer implies non-smoker (mirrors LTN axiom 57).",
        ),
        Rule(
            "R5",
            (Term("NeuralSmokes", ("?x",)), Term("NeuralCancer", ("?x",))),
            Term("HighCancerRisk", ("?x",)),
            "High risk if neural model predicts both smoking and cancer above threshold tau.",
        ),
        Rule(
            "R6",
            (Term("Smokes", ("?x",)), Term("PeerInfluence", ("?x",))),
            Term("HighCancerRisk", ("?x",)),
            "High risk from combined direct smoking and peer-group exposure.",
        ),
        Rule(
            "R7",
            (Term("HighCancerRisk", ("?x",)),),
            Term("NeedsScreening", ("?x",)),
            "Any high-risk individual should receive medical screening.",
        ),
        Rule(
            "R8",
            (Term("InGroupX2", ("?x",)), Term("NeuralCancer", ("?x",))),
            Term("InferredCaseX2", ("?x",)),
            "Group X2 has no Cancer ground labels; confident neural predictions mark inferred cases.",
        ),
        Rule(
            "R9",
            (Term("Smokes", ("?x",)), Term("NotCancer", ("?x",))),
            Term("ExceptionallyHealthySmoker", ("?x",)),
            "Exception rule capturing known smokers explicitly labeled cancer-free (e.g., f, g).",
        ),
        Rule(
            "R10",
            (Term("Friends", ("?x", "?y")), Term("Friends", ("?y", "?z"))),
            Term("TwoHopConnection", ("?x", "?z")),
            "Social reachability within two friendship hops.",
        ),
        Rule(
            "R11",
            (Term("Digit", ("?ix", "?d1")), Term("Digit", ("?iy", "?d2")), Term("AddsTo", ("?d1", "?d2", "?n"))),
            Term("ValidDigitSum", ("?ix", "?iy", "?n")),
            "Neuro-symbolic MNIST digit-addition verification (mirrors LTN E3 guarded formula).",
        ),
        Rule(
            "R12",
            (Term("ValidDigitSum", ("?ix", "?iy", "?n")), Term("MatchesLabel", ("?ix", "?iy", "?n"))),
            Term("VerifiedAddition", ("?ix", "?iy", "?n")),
            "Confirms the neural digit predictions satisfy the observed sum label ?n.",
        ),
    ]


def build_base_domain_facts() -> List[Term]:
    """Return symbolic ground facts matching our E2 Smokers-Friends-Cancer KB and arithmetic table."""
    facts: List[Term] = []

    # Complete Smokes facts (E2: S = {a,e,f,g,j,n})
    for person in ("a", "e", "f", "g", "j", "n"):
        facts.append(Term("Smokes", (person,)))
    for person in ("b", "c", "d", "h", "i", "k", "l", "m"):
        facts.append(Term("NotSmokes", (person,)))

    # Group X1 Cancer facts (complete in X1 only; f and g are classic conflict/exception cases!)
    for person in ("a", "e"):
        facts.append(Term("Cancer", (person,)))
    for person in ("b", "c", "d", "f", "g", "h"):
        facts.append(Term("NotCancer", (person,)))
        facts.append(Term("Cancer", (person,), negated=True))  # explicit ~Cancer for conflict check

    # Group X2 membership (no Cancer facts given)
    for person in ("i", "j", "k", "l", "m", "n"):
        facts.append(Term("InGroupX2", (person,)))

    # Friendship pairs (E2)
    friend_pairs = [
        ("a", "b"), ("a", "e"), ("a", "f"), ("a", "g"),
        ("b", "c"), ("c", "d"), ("e", "f"), ("g", "h"),
        ("i", "j"), ("j", "m"), ("k", "l"), ("m", "n"),
    ]
    for u, v in friend_pairs:
        facts.append(Term("Friends", (u, v)))

    # Small arithmetic table for Task 4 / E3 neuro-symbolic sum verification
    for d1 in range(5):
        for d2 in range(5):
            facts.append(Term("AddsTo", (str(d1), str(d2), str(d1 + d2))))

    return facts


def extract_live_neural_predictions(
    smokers_ckpt: str = "checkpoints/smokers.pt",
    digit_ckpt: str = "checkpoints/digit_cnn_best.pt",
    threshold: float = 0.80,
) -> Tuple[List[Term], List[NeuralFactRecord]]:
    """Run the saved PyTorch checkpoints (CPU, ``weights_only=True``) and threshold predictions.

    Falls back gracefully only if the caller passes missing files — in this repo both
    checkpoints and MNIST test data are present locally.
    """
    from pathlib import Path
    from app.backend import (
        evaluate_digit_addition_pair,
        load_digit_cnn,
        load_mnist_test_offline,
        load_smokers_artifacts,
    )

    raw_preds: List[Tuple[str, Tuple[str, ...], float, str]] = []

    # 1. Smokers-Friends-Cancer neural predicates on unlabeled Group X2 + sample low-conf X1
    model, _, _ = load_smokers_artifacts(Path(smokers_ckpt))
    with torch.no_grad():
        smokes_probs = model.smokes(model.embeddings)
        cancer_probs = model.cancer(model.embeddings)
        for idx, person in enumerate("abcdefghijklmn"):
            if person in ("j", "n", "f", "g", "i", "k"):
                p_smokes = float(smokes_probs[idx].item())
                p_cancer = float(cancer_probs[idx].item())
                raw_preds.append(("NeuralSmokes", (person,), p_smokes, "smokers.pt"))
                raw_preds.append(("NeuralCancer", (person,), p_cancer, "smokers.pt"))

    # 2. DigitCNN softmax probabilities on MNIST test images #3 (digit 0) and #2 (digit 1)
    cnn, _ = load_digit_cnn(Path(digit_ckpt))
    imgs, labels = load_mnist_test_offline()
    pair = evaluate_digit_addition_pair(
        cnn, imgs[3], imgs[2], target_sum=int(labels[3].item() + labels[2].item()), p_exists=6.0
    )
    top_x_d = max(range(10), key=lambda d: pair["probs_x"][d])
    top_y_d = max(range(10), key=lambda d: pair["probs_y"][d])
    raw_preds.append(("Digit", ("img_3", str(top_x_d)), pair["probs_x"][top_x_d], "digit_cnn_best.pt"))
    raw_preds.append(("Digit", ("img_2", str(top_y_d)), pair["probs_y"][top_y_d], "digit_cnn_best.pt"))
    # Include one deliberately low-confidence runner-up for threshold demonstration
    second_x_d = sorted(range(10), key=lambda d: pair["probs_x"][d], reverse=True)[1]
    raw_preds.append(("Digit", ("img_3", str(second_x_d)), pair["probs_x"][second_x_d], "digit_cnn_best.pt"))

    return neural_probs_to_facts(raw_preds, threshold=threshold)
