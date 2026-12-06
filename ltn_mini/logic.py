"""Core Real Logic AST, named-axis Value, Diag, guarded quantifiers, and tracing (SPEC Sec. 1, 3, 7)."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Sequence

import torch

from ltn_mini.operators import And as op_and
from ltn_mini.operators import Iff as op_iff
from ltn_mini.operators import Implies as op_implies
from ltn_mini.operators import Not as op_not
from ltn_mini.operators import Or as op_or
from ltn_mini.quantifiers import exists as q_exists
from ltn_mini.quantifiers import exists_masked as q_exists_masked
from ltn_mini.quantifiers import forall as q_forall
from ltn_mini.quantifiers import forall_masked as q_forall_masked


@dataclass
class Value:
    """Evaluated LTN tensor with one leading axis per free variable (SPEC Sec. 1).

    Attributes:
        tensor: Tensor with shape ``(|G(v_1)|, ..., |G(v_n)|, *feature_shape)``.
        free_vars: Ordered list of variable (or Diag group) names for the leading axes.
    """

    tensor: torch.Tensor
    free_vars: list[str]

    def __post_init__(self) -> None:
        if len(self.free_vars) > self.tensor.ndim:
            raise ValueError(
                f"free_vars {self.free_vars} has more axes than tensor shape {tuple(self.tensor.shape)}"
            )
        if len(set(self.free_vars)) != len(self.free_vars):
            raise ValueError(f"Duplicate free variable axis in {self.free_vars}")

    @property
    def var_shape(self) -> tuple[int, ...]:
        """Return leading variable axis sizes."""
        return tuple(self.tensor.shape[: len(self.free_vars)])

    @property
    def feature_shape(self) -> tuple[int, ...]:
        """Return trailing feature axis sizes."""
        return tuple(self.tensor.shape[len(self.free_vars) :])


def align_values(values: Sequence[Value]) -> tuple[list[torch.Tensor], list[str]]:
    """Align Value objects onto shared named leading axes (SPEC Sec. 1, Paper Eq. 2).

    Preserves each Value's trailing feature axes while permuting, unsqueezing,
    and expanding leading variable axes onto the union of ``free_vars``.
    """
    if not values:
        return [], []

    all_vars: list[str] = []
    var_sizes: dict[str, int] = {}
    for val in values:
        for idx, name in enumerate(val.free_vars):
            size = val.tensor.shape[idx]
            if name not in var_sizes:
                all_vars.append(name)
                var_sizes[name] = size
            elif var_sizes[name] != size:
                raise ValueError(
                    f"Axis '{name}' size mismatch: {var_sizes[name]} vs {size}"
                )

    n_all = len(all_vars)
    full_var_shape = tuple(var_sizes[v] for v in all_vars)
    aligned: list[torch.Tensor] = []

    for val in values:
        t = val.tensor
        n_v = len(val.free_vars)
        feat_shape = t.shape[n_v:]

        if n_v > 1:
            order = sorted(range(n_v), key=lambda i: all_vars.index(val.free_vars[i]))
            if order != list(range(n_v)):
                perm = order + list(range(n_v, t.ndim))
                t = t.permute(*perm)
            ordered_vars = [val.free_vars[i] for i in order]
        else:
            ordered_vars = list(val.free_vars)

        # Insert size-1 axes for variables absent from this Value.
        present = set(ordered_vars)
        for pos, name in enumerate(all_vars):
            if name not in present:
                t = t.unsqueeze(pos)

        target_shape = full_var_shape + feat_shape
        if t.shape != target_shape:
            t = t.expand(target_shape)
        aligned.append(t)

    return aligned, all_vars


def _summarize_value(tensor: torch.Tensor) -> float | list[Any] | dict[str, Any]:
    """Summarize tensor for trace records (SPEC Sec. 7)."""
    det = tensor.detach().cpu()
    if det.numel() == 1:
        return float(det.item())
    if det.numel() <= 32:
        return det.tolist()
    f = det.float()
    return {
        "mean": float(f.mean().item()),
        "min": float(f.min().item()),
        "max": float(f.max().item()),
        "n": int(det.numel()),
    }


def _record_trace(
    trace: list[dict[str, Any]] | None,
    slot: int | None,
    parent_id: int | None,
    kind: str,
    text: str,
    operator: str,
    formula: str,
    params: dict[str, Any],
    inputs: list[int],
    value: Value,
    guard_info: dict[str, Any] | None = None,
    kb_links: dict[str, list[str]] | None = None,
    include_table: bool = False,
) -> None:
    """Populate a pre-allocated trace record when tracing is enabled (SPEC Sec. 7)."""
    if trace is None or slot is None:
        return
    record: dict[str, Any] = {
        "id": slot,
        "parent": parent_id,
        "kind": kind,
        "text": text,
        "operator": operator,
        "formula": formula,
        "params": params,
        "inputs": inputs,
        "free_vars": list(value.free_vars),
        "shape": list(value.tensor.shape),
        "value": _summarize_value(value.tensor),
        "guard": guard_info,
        "kb_links": kb_links if kb_links is not None else {"facts": [], "rules": []},
    }
    if include_table and value.tensor.numel() > 32 and value.tensor.numel() <= 1024:
        record["table"] = value.tensor.detach().cpu().tolist()
    trace[slot] = record


def _as_var_name(v: Var | str) -> str:
    """Extract variable name from a Var node or string."""
    return v.name if isinstance(v, Var) else str(v)


def _eval_with_diag(
    node: Any,
    env: dict[str, Any],
    trace: list[dict[str, Any]] | None,
    parent_id: int | None,
    eps: float,
    forall_p: float | None,
    exists_p: float | None,
    kb: Any,
    diag_aliases: dict[str, str],
) -> tuple[Value, int | None]:
    """Internal recursive evaluator supporting optional trace and Diag aliases."""
    return node._eval(
        env=env,
        trace=trace,
        parent_id=parent_id,
        eps=eps,
        forall_p=forall_p,
        exists_p=exists_p,
        kb=kb,
        diag_aliases=diag_aliases,
    )


class Node:
    """Base class for LTN terms, formulas, and guard expressions."""

    def pretty(self) -> str:
        """Return human-readable formal syntax string."""
        raise NotImplementedError

    def evaluate(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None = None,
        eps: float = 1e-4,
        forall_p: float | None = None,
        exists_p: float | None = None,
        kb: Any = None,
    ) -> Value:
        """Evaluate this node in ``env``; append trace records only if ``trace`` is a list (SPEC Sec. 1, 7)."""
        val, _ = self._eval(
            env=env,
            trace=trace,
            parent_id=None,
            eps=eps,
            forall_p=forall_p,
            exists_p=exists_p,
            kb=kb,
            diag_aliases={},
        )
        return val

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        raise NotImplementedError


@dataclass(frozen=True)
class Diag:
    """Diagonal quantification specification Diag(x1, ..., xh) (SPEC Sec. 3, Paper Eq. 4)."""

    vars: tuple[str, ...]

    def __init__(self, *vars_in: Var | str) -> None:
        if len(vars_in) == 1 and isinstance(vars_in[0], (list, tuple)):
            raw = vars_in[0]
        else:
            raw = vars_in
        names = tuple(_as_var_name(v) for v in raw)
        if len(names) == 0:
            raise ValueError("Diag requires at least one variable")
        object.__setattr__(self, "vars", names)

    def pretty(self) -> str:
        """Format as ``Diag(x, y, ...)``."""
        return f"Diag({', '.join(self.vars)})"


# ---------------------------------------------------------------------------
# Guard expression AST nodes (for declarative / parsed symbolic masks)
# ---------------------------------------------------------------------------

class GuardNode:
    """Base class for symbolic non-differentiable guard mask expressions (SPEC Sec. 3)."""

    def pretty(self) -> str:
        """Return formal syntax string for this guard expression."""
        raise NotImplementedError

    def eval_mask(self, env: dict[str, Any], diag_aliases: dict[str, str]) -> Value:
        """Evaluate guard expression into a Value without recording trace or gradients."""
        raise NotImplementedError


@dataclass(frozen=True)
class GuardLiteral(GuardNode):
    """Numeric constant literal inside a guard expression."""

    value: float | int

    def pretty(self) -> str:
        if isinstance(self.value, int) or float(self.value).is_integer():
            return str(int(self.value))
        return str(self.value)

    def eval_mask(self, env: dict[str, Any], diag_aliases: dict[str, str]) -> Value:
        return Value(torch.tensor(self.value, dtype=torch.float32), [])


@dataclass(frozen=True)
class GuardTermNode(GuardNode):
    """Wrap a term node (Var, Const, Func) inside a guard expression."""

    term: Node

    def pretty(self) -> str:
        return self.term.pretty()

    def eval_mask(self, env: dict[str, Any], diag_aliases: dict[str, str]) -> Value:
        with torch.no_grad():
            val, _ = _eval_with_diag(
                self.term,
                env=env,
                trace=None,
                parent_id=None,
                eps=0.0,
                forall_p=None,
                exists_p=None,
                kb=None,
                diag_aliases=diag_aliases,
            )
        return Value(val.tensor.detach(), val.free_vars)


@dataclass(frozen=True)
class GuardBinOp(GuardNode):
    """Arithmetic operation (+, -, *) inside a guard expression."""

    op: str
    left: GuardNode
    right: GuardNode

    def pretty(self) -> str:
        return f"{self.left.pretty()} {self.op} {self.right.pretty()}"

    def eval_mask(self, env: dict[str, Any], diag_aliases: dict[str, str]) -> Value:
        lv = self.left.eval_mask(env, diag_aliases)
        rv = self.right.eval_mask(env, diag_aliases)
        [lt, rt], free_vars = align_values([lv, rv])
        if self.op == "+":
            out = lt + rt
        elif self.op == "-":
            out = lt - rt
        elif self.op == "*":
            out = lt * rt
        else:
            raise ValueError(f"Unsupported guard arithmetic operator: {self.op}")
        return Value(out, free_vars)


@dataclass(frozen=True)
class GuardCompare(GuardNode):
    """Comparison (=, ==, !=, <, <=, >, >=) producing a Boolean mask (SPEC Sec. 3)."""

    op: str
    left: GuardNode
    right: GuardNode

    def pretty(self) -> str:
        return f"{self.left.pretty()} {self.op} {self.right.pretty()}"

    def eval_mask(self, env: dict[str, Any], diag_aliases: dict[str, str]) -> Value:
        lv = self.left.eval_mask(env, diag_aliases)
        rv = self.right.eval_mask(env, diag_aliases)
        [lt, rt], free_vars = align_values([lv, rv])
        if self.op in ("=", "=="):
            out = lt == rt
        elif self.op == "!=":
            out = lt != rt
        elif self.op == "<":
            out = lt < rt
        elif self.op == "<=":
            out = lt <= rt
        elif self.op == ">":
            out = lt > rt
        elif self.op == ">=":
            out = lt >= rt
        else:
            raise ValueError(f"Unsupported guard comparison operator: {self.op}")
        return Value(out.bool(), free_vars)


@dataclass(frozen=True)
class GuardLogic(GuardNode):
    """Boolean combination (&, |, ~) of guard comparisons."""

    op: str
    left: GuardNode
    right: GuardNode | None = None

    def pretty(self) -> str:
        if self.op == "~":
            return f"~({self.left.pretty()})"
        assert self.right is not None
        return f"({self.left.pretty()} {self.op} {self.right.pretty()})"

    def eval_mask(self, env: dict[str, Any], diag_aliases: dict[str, str]) -> Value:
        if self.op == "~":
            lv = self.left.eval_mask(env, diag_aliases)
            return Value(~lv.tensor.bool(), lv.free_vars)
        assert self.right is not None
        lv = self.left.eval_mask(env, diag_aliases)
        rv = self.right.eval_mask(env, diag_aliases)
        [lt, rt], free_vars = align_values([lv, rv])
        if self.op == "&":
            return Value(lt.bool() & rt.bool(), free_vars)
        if self.op == "|":
            return Value(lt.bool() | rt.bool(), free_vars)
        raise ValueError(f"Unsupported guard boolean operator: {self.op}")


# ---------------------------------------------------------------------------
# Terms and Atoms
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Const(Node):
    """Constant symbol grounded to a tensor with no free variable axes (SPEC Sec. 1)."""

    name: str
    domain: str | None = None

    def pretty(self) -> str:
        return self.name

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        slot = None
        if trace is not None:
            slot = len(trace)
            trace.append({})
        if self.name not in env:
            raise KeyError(f"Constant '{self.name}' not found in env")
        raw = env[self.name]
        tensor = raw if isinstance(raw, torch.Tensor) else torch.tensor(raw, dtype=torch.float32)
        val = Value(tensor, [])
        _record_trace(
            trace, slot, parent_id, "const", self.pretty(),
            "Constant grounding", "G(c)", {}, [], val,
            kb_links=kb.kb_links_for(self) if kb is not None else None,
        )
        return val, slot


@dataclass(frozen=True)
class Var(Node):
    """Variable symbol grounded to a sequence of instances along axis 0 (SPEC Sec. 1)."""

    name: str
    domain: str | None = None

    def pretty(self) -> str:
        return self.name

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        slot = None
        if trace is not None:
            slot = len(trace)
            trace.append({})
        if self.name not in env:
            raise KeyError(f"Variable '{self.name}' not found in env")
        raw = env[self.name]
        tensor = raw if isinstance(raw, torch.Tensor) else torch.tensor(raw)
        if tensor.ndim == 0:
            tensor = tensor.unsqueeze(0)
        axis_name = diag_aliases.get(self.name, self.name)
        val = Value(tensor, [axis_name])
        _record_trace(
            trace, slot, parent_id, "var", self.pretty(),
            "Variable grounding", f"G({self.name})", {}, [], val,
            kb_links=kb.kb_links_for(self) if kb is not None else None,
        )
        return val, slot


def _apply_callable_aligned(
    fn: Callable[..., torch.Tensor],
    arg_values: list[Value],
    is_predicate: bool,
) -> Value:
    """Align term arguments, flatten variable axes into a batch, and invoke ``fn``."""
    if not arg_values:
        out = fn()
        t = out if isinstance(out, torch.Tensor) else torch.tensor(out, dtype=torch.float32)
        return Value(t.reshape(()), [])

    aligned_args, free_vars = align_values(arg_values)
    var_shape = aligned_args[0].shape[: len(free_vars)]
    batch = math.prod(var_shape) if var_shape else 1

    flat_args = []
    for t, av in zip(aligned_args, arg_values):
        feat_shape = av.feature_shape
        flat_args.append(t.reshape(batch, *feat_shape))

    out = fn(*flat_args)
    if not isinstance(out, torch.Tensor):
        out = torch.tensor(out, dtype=torch.float32)

    if is_predicate:
        if not var_shape:
            out_reshaped = out.reshape(())
        else:
            out_reshaped = out.reshape(*var_shape)
    else:
        if not var_shape:
            out_reshaped = out.squeeze(0) if (out.ndim >= 1 and out.shape[0] == 1) else out
        else:
            feat_out = out.shape[1:]
            out_reshaped = out.reshape(*var_shape, *feat_out)
    return Value(out_reshaped, free_vars)


@dataclass(frozen=True)
class Func(Node):
    """Function term f(t1, ..., tk) mapping tensors to tensors (SPEC Sec. 1)."""

    name: str
    args: tuple[Node, ...]

    def __init__(self, name: str, args: Sequence[Node] = ()) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "args", tuple(args))

    def pretty(self) -> str:
        return f"{self.name}({', '.join(a.pretty() for a in self.args)})"

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        slot = None
        if trace is not None:
            slot = len(trace)
            trace.append({})
        if self.name not in env:
            raise KeyError(f"Function '{self.name}' not found in env")
        fn = env[self.name]
        arg_vals: list[Value] = []
        child_ids: list[int] = []
        for a in self.args:
            av, cid = _eval_with_diag(a, env, trace, slot, eps, forall_p, exists_p, kb, diag_aliases)
            arg_vals.append(av)
            if cid is not None:
                child_ids.append(cid)

        val = _apply_callable_aligned(fn, arg_vals, is_predicate=False)
        _record_trace(
            trace, slot, parent_id, "func", self.pretty(),
            f"Function {self.name}", f"G({self.name})(args)", {}, child_ids, val,
            kb_links=kb.kb_links_for(self) if kb is not None else None,
        )
        return val, slot


@dataclass(frozen=True)
class Atom(Node):
    """Predicate application P(t1, ..., tk) outputting truth values in [0, 1] (SPEC Sec. 1)."""

    name: str
    args: tuple[Node, ...]

    def __init__(self, name: str, args: Sequence[Node] = ()) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "args", tuple(args))

    def pretty(self) -> str:
        if not self.args:
            return self.name
        return f"{self.name}({', '.join(a.pretty() for a in self.args)})"

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        slot = None
        if trace is not None:
            slot = len(trace)
            trace.append({})
        if self.name not in env:
            raise KeyError(f"Predicate '{self.name}' not found in env")
        pred = env[self.name]
        arg_vals: list[Value] = []
        child_ids: list[int] = []
        for a in self.args:
            av, cid = _eval_with_diag(a, env, trace, slot, eps, forall_p, exists_p, kb, diag_aliases)
            arg_vals.append(av)
            if cid is not None:
                child_ids.append(cid)

        if callable(pred):
            val = _apply_callable_aligned(pred, arg_vals, is_predicate=True)
        elif not arg_vals:
            t = pred if isinstance(pred, torch.Tensor) else torch.tensor(pred, dtype=torch.float32)
            val = Value(t.reshape(()), [])
        else:
            raise TypeError(f"Predicate '{self.name}' with arguments must be callable")

        _record_trace(
            trace, slot, parent_id, "atom", self.pretty(),
            f"Predicate {self.name}", f"G({self.name})(args) ∈ [0, 1]", {}, child_ids, val,
            kb_links=kb.kb_links_for(self) if kb is not None else None,
            include_table=True,
        )
        return val, slot


# ---------------------------------------------------------------------------
# Logical Connectives
# ---------------------------------------------------------------------------

def _pretty_child(node: Node, min_prec: int) -> str:
    """Wrap child in parentheses when its precedence is lower than ``min_prec``."""
    prec = _node_precedence(node)
    text = node.pretty()
    if prec < min_prec:
        return f"({text})"
    return text


def _node_precedence(node: Node) -> int:
    """Return precedence level matching parser.py: Iff(1) < Implies(2) < Or(3) < And(4) < Not(5) < Atom/Quant(6)."""
    if isinstance(node, Iff):
        return 1
    if isinstance(node, Implies):
        return 2
    if isinstance(node, Or):
        return 3
    if isinstance(node, And):
        return 4
    if isinstance(node, Not):
        return 5
    if isinstance(node, (Forall, Exists)):
        return 0  # quantifier body extends right; parenthesize if nested on left of binary op
    return 6


@dataclass(frozen=True)
class Not(Node):
    """Unary negation ~φ (SPEC Sec. 2, Paper Eq. 15)."""

    child: Node

    def pretty(self) -> str:
        if isinstance(self.child, (Forall, Exists)):
            return f"~({self.child.pretty()})"
        return f"~{_pretty_child(self.child, 5)}"

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        slot = None
        if trace is not None:
            slot = len(trace)
            trace.append({})
        cv, cid = _eval_with_diag(self.child, env, trace, slot, eps, forall_p, exists_p, kb, diag_aliases)
        val = Value(op_not(cv.tensor), cv.free_vars)
        _record_trace(
            trace, slot, parent_id, "not", self.pretty(),
            "Standard negation", "1 - a", {}, [cid] if cid is not None else [], val,
            kb_links=kb.kb_links_for(self) if kb is not None else None,
        )
        return val, slot


@dataclass(frozen=True)
class BinaryOpNode(Node):
    """Shared base for binary logical connectives aligning free-variable axes (SPEC Sec. 1–2)."""

    left: Node
    right: Node

    _kind: ClassVar[str] = ""
    _symbol: ClassVar[str] = ""
    _prec: ClassVar[int] = 0
    _right_assoc: ClassVar[bool] = False
    _op_name: ClassVar[str] = ""
    _formula_str: ClassVar[str] = ""

    def pretty(self) -> str:
        left_min = self._prec + 1 if self._right_assoc else self._prec
        right_min = self._prec if self._right_assoc else self._prec + 1
        return f"{_pretty_child(self.left, left_min)} {self._symbol} {_pretty_child(self.right, right_min)}"

    def _apply(self, a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        raise NotImplementedError

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        slot = None
        if trace is not None:
            slot = len(trace)
            trace.append({})
        lv, lid = _eval_with_diag(self.left, env, trace, slot, eps, forall_p, exists_p, kb, diag_aliases)
        rv, rid = _eval_with_diag(self.right, env, trace, slot, eps, forall_p, exists_p, kb, diag_aliases)
        [lt, rt], free_vars = align_values([lv, rv])
        val = Value(self._apply(lt, rt, eps), free_vars)
        child_ids = [c for c in (lid, rid) if c is not None]
        op_label = f"{self._op_name} (stable)" if eps > 0 else self._op_name
        _record_trace(
            trace, slot, parent_id, self._kind, self.pretty(),
            op_label, self._formula_str, {"eps": eps}, child_ids, val,
            kb_links=kb.kb_links_for(self) if kb is not None else None,
        )
        return val, slot


@dataclass(frozen=True)
class And(BinaryOpNode):
    """Stable product conjunction φ & ψ (SPEC Sec. 2, Paper Eq. 16)."""

    _kind: ClassVar[str] = "and"
    _symbol: ClassVar[str] = "&"
    _prec: ClassVar[int] = 4
    _op_name: ClassVar[str] = "Product conjunction"
    _formula_str: ClassVar[str] = "π0(a) · π0(b)"

    def _apply(self, a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        return op_and(a, b, eps=eps)


@dataclass(frozen=True)
class Or(BinaryOpNode):
    """Stable probabilistic sum disjunction φ | ψ (SPEC Sec. 2, Paper Eq. 17)."""

    _kind: ClassVar[str] = "or"
    _symbol: ClassVar[str] = "|"
    _prec: ClassVar[int] = 3
    _op_name: ClassVar[str] = "Probabilistic sum disjunction"
    _formula_str: ClassVar[str] = "π1(a) + π1(b) - π1(a)·π1(b)"

    def _apply(self, a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        return op_or(a, b, eps=eps)


@dataclass(frozen=True)
class Implies(BinaryOpNode):
    """Stable Reichenbach implication φ -> ψ (SPEC Sec. 2, Paper Eq. 18)."""

    _kind: ClassVar[str] = "implies"
    _symbol: ClassVar[str] = "->"
    _prec: ClassVar[int] = 2
    _right_assoc: ClassVar[bool] = True
    _op_name: ClassVar[str] = "Reichenbach implication"
    _formula_str: ClassVar[str] = "1 - π0(a) + π0(a)·π1(b)"

    def _apply(self, a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        return op_implies(a, b, eps=eps)


@dataclass(frozen=True)
class Iff(BinaryOpNode):
    """Stable biconditional φ <-> ψ (SPEC Sec. 2)."""

    _kind: ClassVar[str] = "iff"
    _symbol: ClassVar[str] = "<->"
    _prec: ClassVar[int] = 1
    _op_name: ClassVar[str] = "Biconditional"
    _formula_str: ClassVar[str] = "And(Implies(a, b), Implies(b, a))"

    def _apply(self, a: torch.Tensor, b: torch.Tensor, eps: float) -> torch.Tensor:
        return op_iff(a, b, eps=eps)


# ---------------------------------------------------------------------------
# Quantifiers (Forall, Exists)
# ---------------------------------------------------------------------------

def _eval_guard(
    guard: GuardNode | Callable[..., torch.Tensor],
    q_vars: tuple[str, ...],
    env: dict[str, Any],
    diag_aliases: dict[str, str],
) -> tuple[Value, str]:
    """Evaluate a declarative GuardNode or Python mask callable into a Boolean Value."""
    if isinstance(guard, GuardNode):
        return guard.eval_mask(env, diag_aliases), guard.pretty()

    sig = inspect.signature(guard)
    param_names = list(sig.parameters.keys())
    if all(p in env for p in param_names):
        var_names = param_names
    elif len(param_names) == len(q_vars):
        var_names = list(q_vars)
    else:
        raise ValueError(
            f"Cannot bind guard callable parameters {param_names} to env or quantifier vars {q_vars}"
        )

    var_vals = []
    for vn in var_names:
        raw = env[vn]
        t = raw if isinstance(raw, torch.Tensor) else torch.tensor(raw)
        if t.ndim == 0:
            t = t.unsqueeze(0)
        axis_name = diag_aliases.get(vn, vn)
        var_vals.append(Value(t.detach(), [axis_name]))

    aligned_tensors, free_vars = align_values(var_vals)
    with torch.no_grad():
        mask_out = guard(*aligned_tensors)
        if isinstance(mask_out, Value):
            return Value(mask_out.tensor.bool(), mask_out.free_vars), getattr(guard, "__name__", "guard")
        mt = mask_out if isinstance(mask_out, torch.Tensor) else torch.tensor(mask_out)
        mt = mt.bool()
    return Value(mt, free_vars), getattr(guard, "__name__", "guard")


def _expand_missing_vars(
    val: Value,
    axis_names: list[str],
    env: dict[str, Any],
    diag_aliases: dict[str, str],
) -> Value:
    """Broadcast ``val`` along any quantified axis absent from ``val.free_vars``."""
    missing = [ax for ax in axis_names if ax not in val.free_vars]
    if not missing:
        return val
    # Map axis_name back to an original variable name in env to inspect instance count.
    rev_alias: dict[str, str] = {}
    for orig, aliased in diag_aliases.items():
        rev_alias.setdefault(aliased, orig)

    dummy_vals = [val]
    for ax in missing:
        orig_name = rev_alias.get(ax, ax)
        raw = env[orig_name]
        k = len(raw) if not isinstance(raw, torch.Tensor) else (1 if raw.ndim == 0 else raw.shape[0])
        dummy_vals.append(Value(torch.ones((k,), dtype=val.tensor.dtype, device=val.tensor.device), [ax]))
    aligned, full_vars = align_values(dummy_vals)
    return Value(aligned[0], full_vars)


@dataclass(frozen=True)
class QuantifierNode(Node):
    """Shared base for Forall and Exists supporting multi-var, Diag, and guarded quantification (SPEC Sec. 2–3)."""

    vars: tuple[str, ...]
    body: Node
    p: float
    guard: GuardNode | Callable[..., torch.Tensor] | None = None
    diag: bool = False

    _kind: ClassVar[str] = ""
    _kw: ClassVar[str] = ""
    _op_name: ClassVar[str] = ""
    _formula_str: ClassVar[str] = ""

    def __init__(
        self,
        vars_or_diag: Diag | Sequence[Var | str] | Var | str,
        body: Node,
        p: float | None = None,
        guard: GuardNode | Callable[..., torch.Tensor] | None = None,
        diag: bool = False,
    ) -> None:
        if isinstance(vars_or_diag, Diag):
            var_names = vars_or_diag.vars
            is_diag = True
        elif isinstance(vars_or_diag, (Var, str)):
            var_names = (_as_var_name(vars_or_diag),)
            is_diag = diag
        else:
            var_names = tuple(_as_var_name(v) for v in vars_or_diag)
            is_diag = diag
        if not var_names:
            raise ValueError("Quantifier requires at least one variable")
        default_p = 2.0 if self._kind == "forall" else 1.0
        object.__setattr__(self, "vars", var_names)
        object.__setattr__(self, "body", body)
        object.__setattr__(self, "p", float(default_p if p is None else p))
        object.__setattr__(self, "guard", guard)
        object.__setattr__(self, "diag", is_diag)

    def pretty(self) -> str:
        vars_str = f"Diag({', '.join(self.vars)})" if self.diag else ", ".join(self.vars)
        guard_str = ""
        if self.guard is not None:
            g_text = self.guard.pretty() if isinstance(self.guard, GuardNode) else getattr(self.guard, "__name__", "guard")
            guard_str = f" [{g_text}]"
        return f"{self._kw} {vars_str}{guard_str}: {self.body.pretty()}"

    def _effective_p(self, forall_p: float | None, exists_p: float | None) -> float:
        raise NotImplementedError

    def _reduce(self, tensor: torch.Tensor, dims: list[int], p: float, eps: float) -> torch.Tensor:
        raise NotImplementedError

    def _reduce_masked(self, tensor: torch.Tensor, mask: torch.Tensor, dims: list[int], p: float, eps: float) -> torch.Tensor:
        raise NotImplementedError

    def _eval(
        self,
        env: dict[str, Any],
        trace: list[dict[str, Any]] | None,
        parent_id: int | None,
        eps: float,
        forall_p: float | None,
        exists_p: float | None,
        kb: Any,
        diag_aliases: dict[str, str],
    ) -> tuple[Value, int | None]:
        slot = None
        if trace is not None:
            slot = len(trace)
            trace.append({})

        inner_aliases = dict(diag_aliases)
        if self.diag:
            lengths = []
            for vn in self.vars:
                if vn not in env:
                    raise KeyError(f"Variable '{vn}' not found in env")
                raw = env[vn]
                k = len(raw) if not isinstance(raw, torch.Tensor) else (1 if raw.ndim == 0 else raw.shape[0])
                lengths.append(k)
            if len(set(lengths)) != 1:
                raise ValueError(f"Diag variables {self.vars} must have equal lengths, got {lengths}")
            diag_axis = f"Diag({','.join(self.vars)})"
            for vn in self.vars:
                inner_aliases[vn] = diag_axis
            q_axes = [diag_axis]
        else:
            q_axes = [inner_aliases.get(vn, vn) for vn in self.vars]

        body_val, child_id = _eval_with_diag(
            self.body, env, trace, slot, eps, forall_p, exists_p, kb, inner_aliases
        )

        p_eff = self._effective_p(forall_p, exists_p)
        guard_info: dict[str, Any] | None = None

        if self.guard is not None:
            mask_val, guard_text = _eval_guard(self.guard, self.vars, env, inner_aliases)
            body_exp = _expand_missing_vars(body_val, q_axes, env, inner_aliases)
            [body_t, mask_t], combined_vars = align_values([body_exp, mask_val])
            reduce_dims = [combined_vars.index(ax) for ax in q_axes]
            remaining_vars = [ax for ax in combined_vars if ax not in q_axes]
            out_t = self._reduce_masked(body_t, mask_t.bool(), dims=reduce_dims, p=p_eff, eps=eps)
            if trace is not None:
                kept = int(mask_t.bool().sum().item())
                total = int(mask_t.numel())
                guard_info = {"text": guard_text, "kept": kept, "total": total}
        else:
            body_exp = _expand_missing_vars(body_val, q_axes, env, inner_aliases)
            reduce_dims = [body_exp.free_vars.index(ax) for ax in q_axes]
            remaining_vars = [ax for ax in body_exp.free_vars if ax not in q_axes]
            out_t = self._reduce(body_exp.tensor, dims=reduce_dims, p=p_eff, eps=eps)

        val = Value(out_t, remaining_vars)
        if trace is not None:
            tags = []
            if self.diag:
                tags.append("Diag")
            if self.guard is not None:
                tags.append("guarded")
            op_label = self._op_name if not tags else f"{self._op_name} ({', '.join(tags)})"
            _record_trace(
                trace, slot, parent_id, self._kind, self.pretty(),
                op_label, self._formula_str, {"p": p_eff, "eps": eps},
                [child_id] if child_id is not None else [], val,
                guard_info=guard_info,
                kb_links=kb.kb_links_for(self) if kb is not None else None,
            )
        return val, slot


@dataclass(frozen=True, init=False)
class Forall(QuantifierNode):
    """Universal quantifier ∀ x1..xh [: guard] φ (SPEC Sec. 2–3, Paper Eq. 12, 20)."""

    _kind: ClassVar[str] = "forall"
    _kw: ClassVar[str] = "forall"
    _op_name: ClassVar[str] = "Generalized mean error A'_pME"
    _formula_str: ClassVar[str] = "1 - (mean((1 - π1(a))^p))^(1/p)"

    def _effective_p(self, forall_p: float | None, exists_p: float | None) -> float:
        return float(self.p if forall_p is None else forall_p)

    def _reduce(self, tensor: torch.Tensor, dims: list[int], p: float, eps: float) -> torch.Tensor:
        return q_forall(tensor, dim=dims, p=p, eps=eps)

    def _reduce_masked(self, tensor: torch.Tensor, mask: torch.Tensor, dims: list[int], p: float, eps: float) -> torch.Tensor:
        return q_forall_masked(tensor, mask, dim=dims, p=p, eps=eps)


@dataclass(frozen=True, init=False)
class Exists(QuantifierNode):
    """Existential quantifier ∃ x1..xh [: guard] φ (SPEC Sec. 2–3, Paper Eq. 11, 19)."""

    _kind: ClassVar[str] = "exists"
    _kw: ClassVar[str] = "exists"
    _op_name: ClassVar[str] = "Generalized mean A'_pM"
    _formula_str: ClassVar[str] = "(mean(π0(a)^p))^(1/p)"

    def _effective_p(self, forall_p: float | None, exists_p: float | None) -> float:
        return float(self.p if exists_p is None else exists_p)

    def _reduce(self, tensor: torch.Tensor, dims: list[int], p: float, eps: float) -> torch.Tensor:
        return q_exists(tensor, dim=dims, p=p, eps=eps)

    def _reduce_masked(self, tensor: torch.Tensor, mask: torch.Tensor, dims: list[int], p: float, eps: float) -> torch.Tensor:
        return q_exists_masked(tensor, mask, dim=dims, p=p, eps=eps)
