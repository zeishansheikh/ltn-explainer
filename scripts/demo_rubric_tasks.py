"""Demonstrate all 5 assignment rubric tasks end-to-end with live PyTorch checkpoints.

Runs:
- Task 2: Domain predicates, constants, facts, and 12 Horn-clause rules.
- Task 3: Custom Python unification, backward chaining, and forward chaining.
- Task 4: Confidence-thresholded neuro-symbolic conversion (tau = 0.80) from real
  checkpoints/smokers.pt and checkpoints/digit_cnn_best.pt predictions.
- Task 5: 6 queries with full reasoning traces (4 successful, 1 unsuccessful,
  1 conflicting/exceptional case).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ltn_mini.symbolic_chaining import (
    SymbolicKnowledgeBase,
    Term,
    build_base_domain_facts,
    build_default_domain_rules,
    extract_live_neural_predictions,
)


def main() -> None:
    threshold = 0.80
    rules = build_default_domain_rules()
    base_facts = build_base_domain_facts()
    neural_facts, audit = extract_live_neural_predictions(
        smokers_ckpt=str(ROOT / "checkpoints/smokers.pt"),
        digit_ckpt=str(ROOT / "checkpoints/digit_cnn_best.pt"),
        threshold=threshold,
    )

    print("=" * 72)
    print("TASK 2: KNOWLEDGE REPRESENTATION (12 Horn-Clause Rules)")
    print("=" * 72)
    for r in rules:
        print(f"  {r}")
    print(f"\nBase ground facts: {len(base_facts)} | Accepted neural facts: {len(neural_facts)}")

    print("\n" + "=" * 72)
    print(f"TASK 4: NEURO-SYMBOLIC INTERFACE (confidence threshold tau = {threshold:.2f})")
    print("=" * 72)
    for rec in audit:
        print(f"  {rec}")

    kb = SymbolicKnowledgeBase(facts=base_facts + neural_facts, rules=rules)
    kb.add_fact(Term("MatchesLabel", ("img_3", "img_2", "1")))

    # Task 5: 6 queries (4 successful, 1 unsuccessful, 1 conflicting/exceptional)
    queries = [
        ("Q1 [SUCCESS — Multi-Hop Risk & Screening]", Term("NeedsScreening", ("j",))),
        ("Q2 [SUCCESS — Neuro-Symbolic Inferred X2 Case]", Term("InferredCaseX2", ("n",))),
        ("Q3 [SUCCESS — Social 2-Hop Reachability]", Term("TwoHopConnection", ("a", "c"))),
        ("Q4 [SUCCESS — Neuro-Symbolic MNIST Digit Sum]", Term("VerifiedAddition", ("img_3", "img_2", "1"))),
        ("Q5 [UNSUCCESSFUL — Goal Not Entailed]", Term("HighCancerRisk", ("c",))),
        ("Q6 [CONFLICT / EXCEPTION — Rule vs Ground Fact]", Term("Cancer", ("f",))),
        ("Q7 [EXCEPTION RULE — Healthy Smoker]", Term("ExceptionallyHealthySmoker", ("f",))),
    ]

    print("\n" + "=" * 72)
    print("TASK 3 & TASK 5: BACKWARD-CHAINING QUERIES & REASONING TRACES")
    print("=" * 72)
    results_json = {
        "threshold_tau": threshold,
        "rules_count": len(rules),
        "neural_audit": [
            {
                "fact": str(rec.fact),
                "confidence": rec.confidence,
                "threshold": rec.threshold,
                "accepted": rec.accepted,
                "source_model": rec.source_model,
            }
            for rec in audit
        ],
        "queries": [],
    }

    for label, q in queries:
        res = kb.backward_chain(q, max_depth=5)
        print(f"\n--- {label} ---")
        for line in res.trace:
            print(line)
        results_json["queries"].append(
            {
                "label": label,
                "query": str(q),
                "success": res.success,
                "substitution": res.substitution,
                "conflict_detected": res.conflict_detected,
                "conflict_details": res.conflict_details,
                "trace": res.trace,
            }
        )

    # Also run bounded forward-chaining summary to verify fixpoint & conflicts
    _, fc_trace, fc_conflicts = kb.forward_chain(max_iterations=4)
    print("\n" + "=" * 72)
    print("FORWARD-CHAINING SUMMARY (Fixpoint & Conflict Detection)")
    print("=" * 72)
    print(f"  Trace lines: {len(fc_trace)} | Detected conflicts: {len(fc_conflicts)}")
    for c in fc_conflicts:
        print(f"  !! {c}")

    out_path = ROOT / "results" / "rubric_symbolic_traces.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results_json, indent=2), encoding="utf-8")
    print(f"\nSaved JSON traces to {out_path}")


if __name__ == "__main__":
    main()
