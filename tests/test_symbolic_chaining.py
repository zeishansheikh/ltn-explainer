"""Unit tests for the from-scratch unification, backward/forward chaining & neuro-symbolic bridge."""

from __future__ import annotations

from ltn_mini.symbolic_chaining import (
    Rule,
    SymbolicKnowledgeBase,
    Term,
    apply_substitution,
    build_base_domain_facts,
    build_default_domain_rules,
    neural_probs_to_facts,
    unify,
)


def test_unification_basic_and_failure() -> None:
    """Verify MGU succeeds on matching predicates/vars and rejects mismatches."""
    mgu = unify(Term("Friends", ("?x", "e")), Term("Friends", ("a", "?y")))
    assert mgu == {"?x": "a", "?y": "e"}
    assert apply_substitution(Term("Friends", ("?x", "?y")), mgu) == Term("Friends", ("a", "e"))

    assert unify(Term("Smokes", ("?x",)), Term("Cancer", ("a",))) is None
    assert unify(Term("Cancer", ("f",)), Term("Cancer", ("f",), negated=True)) is None


def test_twelve_rules_and_neuro_symbolic_threshold() -> None:
    """Confirm Task 2 defines >=10 rules and Task 4 filters strictly by confidence threshold tau."""
    rules = build_default_domain_rules()
    assert len(rules) == 12

    facts, audit = neural_probs_to_facts(
        [
            ("NeuralCancer", ("j",), 0.9825, "smokers.pt"),
            ("NeuralCancer", ("f",), 0.0998, "smokers.pt"),
            ("Digit", ("img_3", "0"), 1.0000, "digit_cnn_best.pt"),
        ],
        threshold=0.80,
    )
    assert len(facts) == 2
    assert Term("NeuralCancer", ("j",)) in facts
    assert Term("Digit", ("img_3", "0")) in facts
    assert Term("NeuralCancer", ("f",)) not in facts
    assert len(audit) == 3 and audit[1].accepted is False


def test_backward_chaining_success_failure_and_conflict() -> None:
    """Verify multi-hop success, unsuccessful query, and conflict/exception detection."""
    rules = build_default_domain_rules()
    facts = build_base_domain_facts() + [
        Term("NeuralSmokes", ("j",)),
        Term("NeuralCancer", ("j",)),
        Term("Digit", ("img_3", "0")),
        Term("Digit", ("img_2", "1")),
        Term("MatchesLabel", ("img_3", "img_2", "1")),
    ]
    kb = SymbolicKnowledgeBase(facts=facts, rules=rules)

    # Successful multi-hop proof
    r1 = kb.backward_chain(Term("NeedsScreening", ("j",)))
    assert r1.success is True and r1.conflict_detected is False

    # Successful neuro-symbolic MNIST proof
    r2 = kb.backward_chain(Term("VerifiedAddition", ("img_3", "img_2", "1")))
    assert r2.success is True

    # Unsuccessful query
    r3 = kb.backward_chain(Term("HighCancerRisk", ("c",)))
    assert r3.success is False

    # Conflict: R3 derives Cancer(f) while ~Cancer(f) is an asserted fact
    r4 = kb.backward_chain(Term("Cancer", ("f",)))
    assert r4.success is True and r4.conflict_detected is True
    assert any("CONFLICT" in line for line in r4.conflict_details)

    # Exception rule: ExceptionallyHealthySmoker(f)
    r5 = kb.backward_chain(Term("ExceptionallyHealthySmoker", ("f",)))
    assert r5.success is True


def test_forward_chaining_detects_conflicts() -> None:
    """Verify bottom-up forward chaining reaches fixpoint and reports f/g conflicts."""
    kb = SymbolicKnowledgeBase(facts=build_base_domain_facts(), rules=build_default_domain_rules())
    derived, trace, conflicts = kb.forward_chain(max_iterations=4)
    assert Term("TwoHopConnection", ("a", "c")) in derived
    assert Term("ExceptionallyHealthySmoker", ("f",)) in derived
    assert any("Cancer(f)" in c for c in conflicts)
    assert len(trace) >= 2
