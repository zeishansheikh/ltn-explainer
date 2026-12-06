"""Recursive-descent formal-logic parser and pretty-printer for LTN (SPEC Sec. 1, 3)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from ltn_mini.logic import (
    And,
    Atom,
    Const,
    Diag,
    Exists,
    Forall,
    Func,
    GuardBinOp,
    GuardCompare,
    GuardLiteral,
    GuardLogic,
    GuardNode,
    GuardTermNode,
    Iff,
    Implies,
    Node,
    Not,
    Or,
    Var,
)


class ParseError(ValueError):
    """Raised when formal LTN formula parsing or symbol validation fails."""


@dataclass
class SymbolTable:
    """Typed symbol table mapping constants, variables, predicates, and functions (SPEC Sec. 1).

    Domain ``"*"`` acts as a wildcard when exact domains are omitted.
    """

    constants: dict[str, str] = field(default_factory=dict)
    variables: dict[str, str] = field(default_factory=dict)
    predicates: dict[str, tuple[str, ...]] = field(default_factory=dict)
    functions: dict[str, tuple[tuple[str, ...], str]] = field(default_factory=dict)

    def add_constant(self, name: str, domain: str = "*") -> None:
        """Register a constant symbol with its domain."""
        self.constants[name] = domain

    def add_variable(self, name: str, domain: str = "*") -> None:
        """Register a variable symbol with its domain."""
        self.variables[name] = domain

    def add_predicate(self, name: str, domains_or_arity: Sequence[str] | int) -> None:
        """Register a predicate symbol with domain tuple or integer arity."""
        if isinstance(domains_or_arity, int):
            self.predicates[name] = ("*",) * domains_or_arity
        else:
            self.predicates[name] = tuple(domains_or_arity)

    def add_function(
        self,
        name: str,
        in_domains: Sequence[str] | int,
        out_domain: str = "*",
    ) -> None:
        """Register a function symbol with input domains/arity and output domain."""
        if isinstance(in_domains, int):
            in_doms = ("*",) * in_domains
        else:
            in_doms = tuple(in_domains)
        self.functions[name] = (in_doms, out_domain)


@dataclass(frozen=True)
class Token:
    """Lexical token with type, text value, and character offset."""

    kind: str
    value: str
    pos: int


_UNICODE_REPLACEMENTS = {
    "↔": "<->",
    "→": "->",
    "¬": "~",
    "∧": "&",
    "∨": "|",
    "∀": "forall ",
    "∃": "exists ",
}

_TOKEN_SPEC = [
    ("COMMENT", r"#[^\n]*"),
    ("WS", r"\s+"),
    ("IFF", r"<->"),
    ("IMPLIES", r"->"),
    ("LE", r"<="),
    ("GE", r">="),
    ("NE", r"!="),
    ("EQ2", r"=="),
    ("EQ", r"="),
    ("LT", r"<"),
    ("GT", r">"),
    ("NOT", r"~"),
    ("AND", r"&"),
    ("OR", r"\|"),
    ("PLUS", r"\+"),
    ("MINUS", r"-"),
    ("MUL", r"\*"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACK", r"\["),
    ("RBRACK", r"\]"),
    ("COMMA", r","),
    ("COLON", r":"),
    ("NUMBER", r"\d+(?:\.\d+)?"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("MISMATCH", r"."),
]

_TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in _TOKEN_SPEC))
_KEYWORDS = {"forall", "exists", "Diag"}


def tokenize(text: str) -> list[Token]:
    """Tokenize formal LTN formula syntax into lexical Tokens."""
    normalized = text
    for u, ascii_op in _UNICODE_REPLACEMENTS.items():
        normalized = normalized.replace(u, ascii_op)

    tokens: list[Token] = []
    for m in _TOKEN_RE.finditer(normalized):
        kind = m.lastgroup
        assert kind is not None
        val = m.group()
        if kind in ("WS", "COMMENT"):
            continue
        if kind == "MISMATCH":
            raise ParseError(f"Unexpected character {val!r} at position {m.start()}")
        if kind == "IDENT" and val in _KEYWORDS:
            kind = val.upper()
        tokens.append(Token(kind, val, m.start()))
    tokens.append(Token("EOF", "", len(normalized)))
    return tokens


class _Parser:
    """Recursive-descent parser implementing precedence: ~ > & > | > -> (right) > <->."""

    def __init__(self, tokens: list[Token], sym: SymbolTable) -> None:
        self.tokens = tokens
        self.sym = sym
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def match(self, kind: str) -> Token | None:
        if self.peek().kind == kind:
            tok = self.tokens[self.pos]
            self.pos += 1
            return tok
        return None

    def expect(self, kind: str, msg: str | None = None) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            detail = msg or f"Expected {kind}, got {tok.kind} ({tok.value!r}) at position {tok.pos}"
            raise ParseError(detail)
        self.pos += 1
        return tok

    def parse(self) -> Node:
        node = self.parse_iff()
        if self.peek().kind != "EOF":
            tok = self.peek()
            raise ParseError(f"Unexpected token {tok.value!r} at position {tok.pos}")
        return node

    def parse_iff(self) -> Node:
        node = self.parse_implies()
        while self.match("IFF"):
            right = self.parse_implies()
            node = Iff(node, right)
        return node

    def parse_implies(self) -> Node:
        node = self.parse_or()
        if self.match("IMPLIES"):
            # Right-associative: A -> B -> C parses as A -> (B -> C).
            right = self.parse_implies()
            node = Implies(node, right)
        return node

    def parse_or(self) -> Node:
        node = self.parse_and()
        while self.match("OR"):
            right = self.parse_and()
            node = Or(node, right)
        return node

    def parse_and(self) -> Node:
        node = self.parse_unary()
        while self.match("AND"):
            right = self.parse_unary()
            node = And(node, right)
        return node

    def parse_unary(self) -> Node:
        if self.match("NOT"):
            return Not(self.parse_unary())
        if self.peek().kind in ("FORALL", "EXISTS"):
            return self.parse_quantifier()
        return self.parse_primary()

    def parse_quantifier(self) -> Node:
        q_tok = self.tokens[self.pos]
        self.pos += 1
        is_forall = q_tok.kind == "FORALL"

        is_diag = False
        var_names: list[str] = []
        if self.match("DIAG"):
            is_diag = True
            self.expect("LPAREN", "Expected '(' after Diag")
            var_names = self._parse_var_list()
            self.expect("RPAREN", "Expected ')' after Diag variable list")
        else:
            var_names = self._parse_var_list()

        guard: GuardNode | None = None
        if self.match("LBRACK"):
            guard = self.parse_guard_or()
            self.expect("RBRACK", "Expected ']' to close guard expression")

        self.expect("COLON", "Expected ':' after quantifier header")
        # Scope extends as far right as possible.
        body = self.parse_iff()

        vars_arg: Diag | list[str] = Diag(*var_names) if is_diag else var_names
        return Forall(vars_arg, body, guard=guard) if is_forall else Exists(vars_arg, body, guard=guard)

    def _parse_var_list(self) -> list[str]:
        names: list[str] = []
        while True:
            tok = self.expect("IDENT", "Expected variable name in quantifier")
            if tok.value not in self.sym.variables:
                if tok.value in self.sym.constants:
                    raise ParseError(f"Symbol '{tok.value}' is a constant, not a variable (pos {tok.pos})")
                raise ParseError(f"Unknown variable '{tok.value}' at position {tok.pos}")
            names.append(tok.value)
            if not self.match("COMMA"):
                break
        return names

    def parse_primary(self) -> Node:
        if self.match("LPAREN"):
            expr = self.parse_iff()
            self.expect("RPAREN", "Expected closing ')'")
            return expr

        tok = self.expect("IDENT", f"Expected formula or predicate, got {self.peek().value!r} at pos {self.peek().pos}")
        name = tok.value

        if self.match("LPAREN"):
            if name in self.sym.functions:
                raise ParseError(f"Function '{name}' cannot be used as a top-level predicate/formula (pos {tok.pos})")
            if name not in self.sym.predicates:
                raise ParseError(f"Unknown predicate '{name}' at position {tok.pos}")
            expected_domains = self.sym.predicates[name]
            args: list[Node] = []
            if self.peek().kind != "RPAREN":
                while True:
                    arg_node, arg_dom = self.parse_term()
                    args.append(arg_node)
                    if not self.match("COMMA"):
                        break
                    # Check domain after collecting or incrementally:
            else:
                arg_dom = ""
            self.expect("RPAREN", f"Expected ')' after arguments of predicate '{name}'")
            if len(args) != len(expected_domains):
                raise ParseError(
                    f"Wrong arity for predicate '{name}': expected {len(expected_domains)}, got {len(args)}"
                )
            for idx, (arg_node, exp_dom) in enumerate(zip(args, expected_domains)):
                act_dom = self._term_domain(arg_node)
                if exp_dom != "*" and act_dom != "*" and exp_dom != act_dom:
                    raise ParseError(
                        f"Domain mismatch for argument {idx + 1} of '{name}': expected '{exp_dom}', got '{act_dom}'"
                    )
            return Atom(name, args)

        # Bare identifier (propositional 0-ary predicate)
        if name in self.sym.predicates:
            expected_domains = self.sym.predicates[name]
            if len(expected_domains) != 0:
                raise ParseError(
                    f"Wrong arity for predicate '{name}': expected {len(expected_domains)} argument(s), got 0"
                )
            return Atom(name, [])
        if name in self.sym.variables:
            raise ParseError(f"Variable '{name}' cannot stand alone as a formula (pos {tok.pos})")
        if name in self.sym.constants:
            raise ParseError(f"Constant '{name}' cannot stand alone as a formula (pos {tok.pos})")
        raise ParseError(f"Unknown symbol '{name}' at position {tok.pos}")

    def _term_domain(self, term: Node) -> str:
        if isinstance(term, Var):
            return term.domain or self.sym.variables.get(term.name, "*")
        if isinstance(term, Const):
            return term.domain or self.sym.constants.get(term.name, "*")
        if isinstance(term, Func):
            return self.sym.functions[term.name][1]
        return "*"

    def parse_term(self) -> tuple[Node, str]:
        tok = self.expect("IDENT", f"Expected term (variable, constant, or function) at pos {self.peek().pos}")
        name = tok.value

        if self.match("LPAREN"):
            if name in self.sym.predicates:
                raise ParseError(f"Predicate '{name}' cannot be used as a term argument (pos {tok.pos})")
            if name not in self.sym.functions:
                raise ParseError(f"Unknown function '{name}' at position {tok.pos}")
            in_domains, out_domain = self.sym.functions[name]
            args: list[Node] = []
            if self.peek().kind != "RPAREN":
                while True:
                    arg_node, _ = self.parse_term()
                    args.append(arg_node)
                    if not self.match("COMMA"):
                        break
            self.expect("RPAREN", f"Expected ')' after arguments of function '{name}'")
            if len(args) != len(in_domains):
                raise ParseError(
                    f"Wrong arity for function '{name}': expected {len(in_domains)}, got {len(args)}"
                )
            for idx, (arg_node, exp_dom) in enumerate(zip(args, in_domains)):
                act_dom = self._term_domain(arg_node)
                if exp_dom != "*" and act_dom != "*" and exp_dom != act_dom:
                    raise ParseError(
                        f"Domain mismatch for argument {idx + 1} of function '{name}': expected '{exp_dom}', got '{act_dom}'"
                    )
            return Func(name, args), out_domain

        if name in self.sym.variables:
            dom = self.sym.variables[name]
            return Var(name, dom), dom
        if name in self.sym.constants:
            dom = self.sym.constants[name]
            return Const(name, dom), dom
        if name in self.sym.predicates:
            raise ParseError(f"Predicate '{name}' cannot be used as a term (pos {tok.pos})")
        raise ParseError(f"Unknown symbol '{name}' at position {tok.pos}")

    # --- Guard expression parsing ---

    def parse_guard_or(self) -> GuardNode:
        node = self.parse_guard_and()
        while self.match("OR"):
            node = GuardLogic("|", node, self.parse_guard_and())
        return node

    def parse_guard_and(self) -> GuardNode:
        node = self.parse_guard_not()
        while self.match("AND"):
            node = GuardLogic("&", node, self.parse_guard_not())
        return node

    def parse_guard_not(self) -> GuardNode:
        if self.match("NOT"):
            return GuardLogic("~", self.parse_guard_not())
        return self.parse_guard_cmp()

    def parse_guard_cmp(self) -> GuardNode:
        if self.match("LPAREN"):
            # Could be parenthesized guard logic OR parenthesized arithmetic term.
            saved = self.pos
            try:
                inner = self.parse_guard_or()
                self.expect("RPAREN")
                if self.peek().kind in ("AND", "OR", "RBRACK", "RPAREN"):
                    return inner
            except ParseError:
                pass
            self.pos = saved - 1  # rewind to '(' and parse as arithmetic comparison

        left = self.parse_guard_add()
        cmp_tok = self.peek()
        if cmp_tok.kind in ("EQ", "EQ2", "NE", "LT", "LE", "GT", "GE"):
            self.pos += 1
            right = self.parse_guard_add()
            return GuardCompare(cmp_tok.value, left, right)
        raise ParseError(f"Expected comparison operator in guard at position {cmp_tok.pos}")

    def parse_guard_add(self) -> GuardNode:
        node = self.parse_guard_mul()
        while self.peek().kind in ("PLUS", "MINUS"):
            op = self.tokens[self.pos].value
            self.pos += 1
            node = GuardBinOp(op, node, self.parse_guard_mul())
        return node

    def parse_guard_mul(self) -> GuardNode:
        node = self.parse_guard_atom()
        while self.match("MUL"):
            node = GuardBinOp("*", node, self.parse_guard_atom())
        return node

    def parse_guard_atom(self) -> GuardNode:
        if self.match("LPAREN"):
            expr = self.parse_guard_add()
            self.expect("RPAREN", "Expected ')' in guard expression")
            return expr
        if self.peek().kind == "NUMBER":
            tok = self.tokens[self.pos]
            self.pos += 1
            val: int | float = float(tok.value) if "." in tok.value else int(tok.value)
            return GuardLiteral(val)
        term, _ = self.parse_term()
        return GuardTermNode(term)


def parse_formula(text: str, symbol_table: SymbolTable) -> Node:
    """Parse formal LTN syntax into an AST Node validated against ``symbol_table`` (SPEC Sec. 1, 3)."""
    tokens = tokenize(text)
    if len(tokens) == 1 and tokens[0].kind == "EOF":
        raise ParseError("Empty formula")
    return _Parser(tokens, symbol_table).parse()


def format_formula(node: Node) -> str:
    """Pretty-print an AST Node back into formal LTN syntax (SPEC Sec. 7)."""
    return node.pretty()
