"""Unit tests for ltn_mini.logic, knowledge_base, parser, Diag, guards, and tracing (SPEC Sec. 1, 3, 7)."""

import math
import pytest
import torch

from ltn_mini.knowledge_base import KnowledgeBase
from ltn_mini.logic import (
    Atom,
    Const,
    Diag,
    Exists,
    Forall,
    Implies,
    Not,
    Var,
)
from ltn_mini.parser import ParseError, SymbolTable, format_formula, parse_formula


def test_diag_axis_length_10_not_100() -> None:
    x_vals = torch.arange(10, dtype=torch.float32)
    y_vals = torch.arange(10, dtype=torch.float32)

    def eq_pred(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return (a == b).float()

    env = {"x": x_vals, "y": y_vals, "Eq": eq_pred}
    f_diag = Forall(Diag("x", "y"), Atom("Eq", [Var("x"), Var("y")]), p=2.0)
    trace: list[dict] = []
    val_diag = f_diag.evaluate(env, trace=trace, eps=0.0)

    # Child Atom Eq(x, y) inside Diag must have shape [10], not [10, 10] = 100.
    atom_rec = next(r for r in trace if r["kind"] == "atom")
    assert atom_rec["shape"] == [10]
    assert torch.isclose(val_diag.tensor, torch.tensor(1.0), atol=1e-6)

    # Compare with non-Diag Forall([x, y]) which builds all 10x10 = 100 pairs (only 10/100 are equal).
    f_full = Forall(["x", "y"], Atom("Eq", [Var("x"), Var("y")]), p=1.0)
    trace_full: list[dict] = []
    val_full = f_full.evaluate(env, trace=trace_full, eps=0.0)
    atom_full = next(r for r in trace_full if r["kind"] == "atom")
    assert atom_full["shape"] == [10, 10]
    assert torch.isclose(val_full.tensor, torch.tensor(0.1), atol=1e-6)


def test_guarded_vs_implication_through_logic_path() -> None:
    m_vals = torch.tensor([0.0, 1.0, 1.0])
    phi_vals = torch.tensor([0.2, 0.7, 0.8], requires_grad=True)
    idx = torch.arange(3)

    env = {
        "x": idx,
        "m": lambda i: m_vals[i],
        "phi": lambda i: phi_vals[i],
        "is_safe": lambda i: m_vals[i],
    }

    # Implication form: forall x: m(x) -> phi(x) with eps=0, p=1 -> 0.8333...
    f_impl = Forall(["x"], Implies(Atom("m", [Var("x")]), Atom("phi", [Var("x")])), p=1.0)
    val_impl = f_impl.evaluate(env, eps=0.0)
    assert torch.isclose(val_impl.tensor, torch.tensor((1.0 + 0.7 + 0.8) / 3.0), atol=1e-6)

    # Guarded form via Python callable: forall x [is_safe(x) > 0]: phi(x) -> 0.75
    f_guard = Forall(["x"], Atom("phi", [Var("x")]), p=1.0, guard=lambda x: m_vals[x] > 0)
    val_guard = f_guard.evaluate(env, eps=0.0)
    assert torch.isclose(val_guard.tensor, torch.tensor(0.75), atol=1e-6)

    # Guarded entry x=0 must receive zero gradient.
    grad = torch.autograd.grad(val_guard.tensor, phi_vals)[0]
    assert grad[0].item() == 0.0
    assert grad[1].item() > 0.0 and grad[2].item() > 0.0


def test_axes_2d_1d_and_quantifier_order_matters() -> None:
    # Matrix P(x, y) = I_2 = [[1, 0], [0, 1]]
    mat = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    env = {
        "x": torch.tensor([0, 1]),
        "y": torch.tensor([0, 1]),
        "P": lambda ix, iy: mat[ix, iy],
    }

    atom_val = Atom("P", [Var("x"), Var("y")]).evaluate(env)
    assert atom_val.free_vars == ["x", "y"]
    assert atom_val.tensor.shape == (2, 2)

    inner_exists = Exists(["y"], Atom("P", [Var("x"), Var("y")]), p=2.0).evaluate(env, eps=0.0)
    assert inner_exists.free_vars == ["x"]
    assert inner_exists.tensor.shape == (2,)

    # For p=2 (not bi-symmetric): forall x exists y P(x,y) != exists y forall x P(x,y)
    fe = Forall(["x"], Exists(["y"], Atom("P", [Var("x"), Var("y")]), p=2.0), p=2.0).evaluate(env, eps=0.0)
    ef = Exists(["y"], Forall(["x"], Atom("P", [Var("x"), Var("y")]), p=2.0), p=2.0).evaluate(env, eps=0.0)
    assert torch.isclose(fe.tensor, torch.tensor(math.sqrt(0.5)), atol=1e-6)
    assert torch.isclose(ef.tensor, torch.tensor(1.0 - math.sqrt(0.5)), atol=1e-6)
    assert not torch.isclose(fe.tensor, ef.tensor, atol=1e-3)


def _sample_symbol_table() -> SymbolTable:
    sym = SymbolTable()
    sym.add_constant("a", "people")
    sym.add_constant("b", "people")
    sym.add_variable("x", "people")
    sym.add_variable("y", "people")
    sym.add_variable("n", "results")
    sym.add_variable("d1", "digits")
    sym.add_variable("d2", "digits")
    sym.add_predicate("Smokes", ("people",))
    sym.add_predicate("Cancer", ("people",))
    sym.add_predicate("Friends", ("people", "people"))
    sym.add_predicate("P", ("people",))
    sym.add_predicate("A", ())
    sym.add_predicate("B", ())
    sym.add_predicate("digit", ("people", "digits"))
    sym.add_function("age", ("people",), "int")
    return sym


def test_parser_round_trip_8_formulas() -> None:
    sym = _sample_symbol_table()
    samples = [
        "~Smokes(a)",
        "Smokes(a) | Cancer(a)",
        "A <-> B",
        "A -> B -> A",
        "forall x, y: (Friends(x, y) & Smokes(x)) -> Smokes(y)",
        "exists y: Friends(x, y)",
        "forall x [age(x) > 10]: P(x)",
        "forall Diag(x, y, n): exists d1, d2 [d1 + d2 = n]: digit(x, d1) & digit(y, d2)",
    ]
    for s in samples:
        ast1 = parse_formula(s, sym)
        printed = format_formula(ast1)
        ast2 = parse_formula(printed, sym)
        assert ast1 == ast2, f"Round-trip mismatch for {s!r} -> {printed!r}"

    # Verify right-associativity of -> explicitly
    imp_ast = parse_formula("A -> B -> A", sym)
    assert isinstance(imp_ast, Implies)
    assert isinstance(imp_ast.right, Implies)


def test_parser_error_messages() -> None:
    sym = _sample_symbol_table()
    bad_cases = [
        ("UnknownPred(a)", "Unknown predicate"),
        ("Smokes(a, b)", "Wrong arity"),
        ("Friends(a)", "Wrong arity"),
        ("Friends(a, d1)", "Domain mismatch"),
        ("age(a)", "Function 'age' cannot be used"),
        ("forall a: Smokes(a)", "is a constant, not a variable"),
        ("forall x: Smokes(x", "Expected ')'"),
        ("forall x [age(x)]: P(x)", "comparison"),
    ]
    for expr, expected_substr in bad_cases:
        with pytest.raises(ParseError) as exc_info:
            parse_formula(expr, sym)
        assert expected_substr in str(exc_info.value), f"Got {str(exc_info.value)!r} for {expr!r}"


def test_trace_structure_and_kb_links() -> None:
    kb = KnowledgeBase(sat_p=2.0, eps=1e-4)
    people = torch.tensor([0, 1, 2])
    smokes_tbl = torch.tensor([0.9, 0.2, 0.8])
    cancer_tbl = torch.tensor([0.8, 0.1, 0.3])

    kb.add_constant("a", "people", torch.tensor(0))
    kb.add_variable("x", "people", people)
    kb.add_predicate("Smokes", ("people",), lambda i: smokes_tbl[i])
    kb.add_predicate("Cancer", ("people",), lambda i: cancer_tbl[i])

    kb.add_axiom("Smokes(a)", label="(F1)", tag="fact")
    kb.add_axiom("forall x: Smokes(x) -> Cancer(x)", label="(R1)", tag="rule")

    val, trace = kb.query("forall x: Smokes(x) -> Cancer(x)", trace=True, forall_p=5.0)
    assert trace is not None and len(trace) > 0

    root = trace[0]
    assert root["id"] == 0
    assert root["parent"] is None
    assert root["kind"] == "forall"
    assert root["params"]["p"] == 5.0
    assert math.isclose(root["value"], val.tensor.item(), rel_tol=1e-6, abs_tol=1e-6)

    ids = {rec["id"] for rec in trace}
    for rec in trace:
        assert rec["kind"]
        assert rec["operator"]
        assert rec["formula"]
        for cid in rec["inputs"]:
            assert cid in ids
            assert trace[cid]["parent"] == rec["id"]

    # Atom Smokes(a) should link to fact (F1) and rule (R1).
    _, trace_atom = kb.query("Smokes(a)", trace=True)
    assert trace_atom is not None
    atom_links = trace_atom[0]["kb_links"]
    assert any("F1" in f for f in atom_links["facts"])
    assert any("R1" in r for r in atom_links["rules"])


def test_nested_diag_and_guarded_digit_sum_evaluation() -> None:
    # Verify parsed Diag + guarded exists evaluates properly on a 2-example batch.
    sym = SymbolTable()
    sym.add_variable("x", "img")
    sym.add_variable("y", "img")
    sym.add_variable("n", "res")
    sym.add_variable("d1", "dig")
    sym.add_variable("d2", "dig")
    sym.add_predicate("digit", ("img", "dig"))

    formula = parse_formula(
        "forall Diag(x, y, n): exists d1, d2 [d1 + d2 = n]: digit(x, d1) & digit(y, d2)",
        sym,
    )

    # Batch of 2 pairs: (x=1, y=2, n=3) and (x=4, y=5, n=9)
    probs = torch.zeros((4, 10))
    probs[0, 1] = 1.0
    probs[1, 2] = 1.0
    probs[2, 4] = 1.0
    probs[3, 5] = 1.0

    env = {
        "x": torch.tensor([0, 2]),
        "y": torch.tensor([1, 3]),
        "n": torch.tensor([3, 9]),
        "d1": torch.arange(10),
        "d2": torch.arange(10),
        "digit": lambda img_idx, d: probs[img_idx, d],
    }
    trace: list[dict] = []
    val = formula.evaluate(env, trace=trace, eps=0.0)
    assert val.free_vars == []
    # For n=3 (4 valid pairs, 1 true -> 0.25) and n=9 (10 valid pairs, 1 true -> 0.10),
    # Forall(p=2) gives 1 - sqrt(((1-0.25)^2 + (1-0.10)^2)/2).
    expected = 1.0 - math.sqrt(((1.0 - 0.25) ** 2 + (1.0 - 0.10) ** 2) / 2.0)
    assert torch.isclose(val.tensor, torch.tensor(expected), atol=1e-6)
    exists_rec = next(r for r in trace if r["kind"] == "exists")
    assert exists_rec["guard"] is not None
    assert exists_rec["guard"]["total"] == 2 * 10 * 10
    # Sums 3 (4 pairs) and 9 (10 pairs) -> 14 valid entries out of 200.
    assert exists_rec["guard"]["kept"] == 14
