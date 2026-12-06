"""Console demo printing the full trace tree for a tiny 3-person KnowledgeBase (M3 gate)."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from ltn_mini.knowledge_base import KnowledgeBase


def build_demo_kb() -> KnowledgeBase:
    """Create a 3-person KnowledgeBase with fixed lookup tables for Smokes and Cancer."""
    kb = KnowledgeBase(sat_p=2.0, eps=1e-4)
    people_names = ["a", "b", "c"]
    smokes_table = torch.tensor([0.90, 0.20, 0.85], dtype=torch.float32)
    cancer_table = torch.tensor([0.85, 0.10, 0.30], dtype=torch.float32)

    for idx, name in enumerate(people_names):
        kb.add_constant(name, "people", torch.tensor(idx))
    kb.add_variable("x", "people", torch.arange(len(people_names)))

    kb.add_predicate("Smokes", ("people",), lambda i: smokes_table[i])
    kb.add_predicate("Cancer", ("people",), lambda i: cancer_table[i])

    kb.add_axiom("Smokes(a)", label="(F1)", tag="fact")
    kb.add_axiom("Cancer(a)", label="(F2)", tag="fact")
    kb.add_axiom("forall x: Smokes(x) -> Cancer(x)", label="(R1)", tag="rule")
    return kb


def print_trace_tree(trace: list[dict], node_id: int = 0, indent: int = 0) -> None:
    """Recursively print a trace tree with indentation, operators, formulas, and values."""
    rec = trace[node_id]
    pad = "  " * indent
    params_str = ", ".join(f"{k}={v}" for k, v in rec["params"].items())
    params_part = f" [{params_str}]" if params_str else ""
    guard_part = ""
    if rec["guard"] is not None:
        g = rec["guard"]
        guard_part = f" | guard=({g['text']}: {g['kept']}/{g['total']})"

    print(
        f"{pad}- [{rec['kind']}] {rec['text']}\n"
        f"{pad}    op: {rec['operator']}{params_part} | formula: {rec['formula']}{guard_part}\n"
        f"{pad}    free_vars={rec['free_vars']} shape={rec['shape']} value={rec['value']}"
    )
    if rec["kb_links"]["facts"] or rec["kb_links"]["rules"]:
        print(f"{pad}    kb_links: facts={rec['kb_links']['facts']} rules={rec['kb_links']['rules']}")
    for child_id in rec["inputs"]:
        print_trace_tree(trace, child_id, indent + 1)


def main() -> None:
    """Evaluate `forall x: Smokes(x) -> Cancer(x)` and print its trace tree."""
    kb = build_demo_kb()
    query_str = "forall x: Smokes(x) -> Cancer(x)"
    val, trace = kb.query(query_str, trace=True, forall_p=5.0)
    print(f"Query: {query_str}")
    print(f"Result: {val.tensor.item():.6f}\n")
    assert trace is not None
    print_trace_tree(trace)


if __name__ == "__main__":
    main()
