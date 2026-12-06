"""KnowledgeBase container for LTN symbols, axioms, satisfiability, and query tracing (SPEC Sec. 4, 7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from ltn_mini.logic import Atom, Const, Func, Node, QuantifierNode, Value, Var
from ltn_mini.parser import SymbolTable, parse_formula
from ltn_mini.sat import sat_agg, sat_loss


@dataclass
class Axiom:
    """Closed LTN formula belonging to a KnowledgeBase (SPEC Sec. 4, Paper Def. 4)."""

    formula: Node
    label: str = ""
    tag: str = "rule"  # "fact" or "rule"
    p: float | None = None

    def __post_init__(self) -> None:
        if self.tag not in ("fact", "rule"):
            raise ValueError(f"Axiom tag must be 'fact' or 'rule', got {self.tag!r}")


def _collect_symbols(node: Any) -> tuple[set[str], set[str]]:
    """Collect predicate names and constant names appearing inside ``node``."""
    preds: set[str] = set()
    consts: set[str] = set()

    def walk(n: Any) -> None:
        if isinstance(n, Atom):
            preds.add(n.name)
            for a in n.args:
                walk(a)
        elif isinstance(n, Func):
            for a in n.args:
                walk(a)
        elif isinstance(n, Const):
            consts.add(n.name)
        elif isinstance(n, Var):
            return
        elif hasattr(n, "child"):
            walk(n.child)
        elif hasattr(n, "left") and hasattr(n, "right"):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, QuantifierNode):
            walk(n.body)

    walk(node)
    return preds, consts


class KnowledgeBase:
    """Real Logic theory storing symbols, groundings, axioms, and query tracing (SPEC Sec. 4, 7)."""

    def __init__(self, sat_p: float = 2.0, eps: float = 1e-4) -> None:
        self.sat_p = sat_p
        self.eps = eps
        self.domains: list[str] = []
        self.constants: dict[str, tuple[str, Any]] = {}
        self.variables: dict[str, tuple[str, Any]] = {}
        self.predicates: dict[str, tuple[tuple[str, ...], Callable[..., Any] | torch.Tensor]] = {}
        self.functions: dict[str, tuple[tuple[str, ...], str, Callable[..., Any]]] = {}
        self.axioms: list[Axiom] = []

    def add_domain(self, name: str) -> None:
        """Register a domain name (SPEC Sec. 1)."""
        if name not in self.domains:
            self.domains.append(name)

    def add_constant(self, name: str, domain: str, value: Any) -> None:
        """Register a constant and its tensor/callable grounding (SPEC Sec. 1)."""
        self.add_domain(domain)
        self.constants[name] = (domain, value)

    def add_variable(self, name: str, domain: str, value: Any) -> None:
        """Register a variable and its sequence of k instance groundings (SPEC Sec. 1)."""
        self.add_domain(domain)
        self.variables[name] = (domain, value)

    def add_predicate(
        self,
        name: str,
        in_domains: Sequence[str],
        fn: Callable[..., Any] | torch.Tensor,
    ) -> None:
        """Register a predicate symbol with input domains and PyTorch module/callable."""
        for d in in_domains:
            self.add_domain(d)
        self.predicates[name] = (tuple(in_domains), fn)

    def add_function(
        self,
        name: str,
        in_domains: Sequence[str],
        out_domain: str,
        fn: Callable[..., Any],
    ) -> None:
        """Register a function symbol with input/output domains and callable."""
        for d in in_domains:
            self.add_domain(d)
        self.add_domain(out_domain)
        self.functions[name] = (tuple(in_domains), out_domain, fn)

    def symbol_table(self) -> SymbolTable:
        """Build a SymbolTable reflecting all registered KB symbols."""
        return SymbolTable(
            constants={k: dom for k, (dom, _) in self.constants.items()},
            variables={k: dom for k, (dom, _) in self.variables.items()},
            predicates={k: doms for k, (doms, _) in self.predicates.items()},
            functions={k: (in_d, out_d) for k, (in_d, out_d, _) in self.functions.items()},
        )

    def add_axiom(
        self,
        formula: Node | str,
        label: str = "",
        tag: str = "rule",
        p: float | None = None,
    ) -> Axiom:
        """Add an axiom (fact or rule); strings are parsed against this KB's SymbolTable."""
        node = parse_formula(formula, self.symbol_table()) if isinstance(formula, str) else formula
        ax = Axiom(formula=node, label=label, tag=tag, p=p)
        self.axioms.append(ax)
        return ax

    def build_env(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Construct an evaluation environment mapping symbols to their current groundings."""
        env: dict[str, Any] = {}
        for k, (_, val) in self.constants.items():
            env[k] = val() if callable(val) and not isinstance(val, torch.Tensor) else val
        for k, (_, val) in self.variables.items():
            env[k] = val() if callable(val) and not isinstance(val, torch.Tensor) else val
        for k, (_, fn) in self.predicates.items():
            env[k] = fn
        for k, (_, _, fn) in self.functions.items():
            env[k] = fn
        if overrides:
            env.update(overrides)
        return env

    def axiom_values(
        self,
        env: dict[str, Any] | None = None,
        eps: float | None = None,
        exists_p: float | None = None,
    ) -> list[torch.Tensor]:
        """Evaluate every axiom with tracing disabled (trace=None) and return scalar tensors (SPEC Sec. 4)."""
        eval_env = self.build_env(env)
        eff_eps = self.eps if eps is None else eps
        vals: list[torch.Tensor] = []
        for ax in self.axioms:
            v = ax.formula.evaluate(
                eval_env,
                trace=None,
                eps=eff_eps,
                forall_p=ax.p,
                exists_p=exists_p,
                kb=None,
            )
            vals.append(v.tensor.reshape(()))
        return vals

    def sat(
        self,
        p: float | None = None,
        eps: float | None = None,
        env: dict[str, Any] | None = None,
        exists_p: float | None = None,
    ) -> torch.Tensor:
        """Compute SatAgg over all axioms in this KnowledgeBase (SPEC Sec. 4, Paper Def. 5)."""
        agg_p = self.sat_p if p is None else p
        eff_eps = self.eps if eps is None else eps
        return sat_agg(self.axiom_values(env=env, eps=eff_eps, exists_p=exists_p), p=agg_p, eps=eff_eps)

    def loss(
        self,
        p: float | None = None,
        eps: float | None = None,
        env: dict[str, Any] | None = None,
        exists_p: float | None = None,
    ) -> torch.Tensor:
        """Compute training loss 1 - SatAgg (SPEC Sec. 4, Paper Sec. 3.2)."""
        agg_p = self.sat_p if p is None else p
        eff_eps = self.eps if eps is None else eps
        return sat_loss(self.axiom_values(env=env, eps=eff_eps, exists_p=exists_p), p=agg_p, eps=eff_eps)

    def query(
        self,
        formula: Node | str,
        trace: bool = True,
        forall_p: float | None = None,
        exists_p: float | None = None,
        eps: float | None = None,
        env: dict[str, Any] | None = None,
    ) -> tuple[Value, list[dict[str, Any]] | None]:
        """Evaluate a truth/value query and optionally collect its full trace tree (SPEC Sec. 5, 7)."""
        node = parse_formula(formula, self.symbol_table()) if isinstance(formula, str) else formula
        eval_env = self.build_env(env)
        eff_eps = self.eps if eps is None else eps
        trace_list: list[dict[str, Any]] | None = [] if trace else None
        val = node.evaluate(
            eval_env,
            trace=trace_list,
            eps=eff_eps,
            forall_p=forall_p,
            exists_p=exists_p,
            kb=self if trace else None,
        )
        return val, trace_list

    def kb_links_for(self, node: Node) -> dict[str, list[str]]:
        """Find KB facts (matching predicate & constants) and rules (matching predicate) for ``node`` (SPEC Sec. 7)."""
        node_preds, node_consts = _collect_symbols(node)
        facts: list[str] = []
        rules: list[str] = []
        if not node_preds and not node_consts:
            return {"facts": facts, "rules": rules}

        for ax in self.axioms:
            ax_preds, ax_consts = _collect_symbols(ax.formula)
            prefix = f"{ax.label} " if ax.label else ""
            text = f"{prefix}{ax.formula.pretty()}".strip()
            if ax.tag == "fact":
                pred_match = bool(node_preds & ax_preds) if node_preds else True
                const_match = (node_consts <= ax_consts) if node_consts else True
                if pred_match and const_match and (node_preds or node_consts):
                    facts.append(f"{text} [given]")
            else:
                if node_preds & ax_preds:
                    rules.append(text)
        return {"facts": facts, "rules": rules}
