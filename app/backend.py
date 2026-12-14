"""Pure-Python backend helpers for the Streamlit LTN Explainability UI (CPU, offline, weights_only=True)."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torchvision import datasets

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.exp2_smokers import PEOPLE, SmokersModel, build_smokers_kb
from experiments.exp3_digits import DigitCNN
from ltn_mini.knowledge_base import KnowledgeBase
from ltn_mini.operators import And as op_and
from ltn_mini.quantifiers import exists_masked

TRACE_DISCLAIMER = "The trace explains the logic, not why the neural network produced a given predicate value."

EXAMPLE_QUERIES: dict[str, str] = {
    "phi1: Cancer(p) -> Smokes(p)": "forall p: Cancer(p) -> Smokes(p)",
    "phi2: (Cancer(p) | Cancer(q)) -> Friends(p, q)": "forall p, q: (Cancer(p) | Cancer(q)) -> Friends(p, q)",
    "Fact: Smokes(a)": "Smokes(a)",
    "Fact: Friends(a, b)": "Friends(a, b)",
    "Rule: forall x: Smokes(x) -> Cancer(x)": "forall x: Smokes(x) -> Cancer(x)",
    "Existential: exists y: Friends(a, y)": "exists y: Friends(a, y)",
    "Nested: forall x: exists y: Friends(x, y)": "forall x: exists y: Friends(x, y)",
    "False statement: Cancer(b)": "Cancer(b)",
}


def compute_verdict(value: float, q: float = 0.75) -> str:
    """Apply the UI convention verdict rule (>= q TRUE, <= 1-q FALSE, else UNCERTAIN)."""
    if value >= q:
        return "TRUE"
    if value <= 1.0 - q:
        return "FALSE"
    return "UNCERTAIN"


def load_smokers_artifacts(
    ckpt_path: Path = REPO_ROOT / "checkpoints" / "smokers.pt",
) -> tuple[SmokersModel, KnowledgeBase, dict[str, Any]]:
    """Load the trained SmokersModel with ``weights_only=True`` on CPU and rebuild its KnowledgeBase."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint '{ckpt_path}'. Run `python experiments/exp2_smokers.py` first."
        )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SmokersModel()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    kb = build_smokers_kb(model)
    meta = {
        "seed": ckpt.get("seed"),
        "epochs": ckpt.get("epochs"),
        "sat_after": ckpt.get("sat_after"),
        "phi1_after": ckpt.get("phi1_after"),
        "phi2_after": ckpt.get("phi2_after"),
    }
    return model, kb, meta


def run_smokers_query(
    kb: KnowledgeBase,
    formula_str: str,
    forall_p: float = 5.0,
    exists_p: float = 6.0,
    q: float = 0.75,
) -> dict[str, Any]:
    """Evaluate a formal query on the Smokers KB with tracing enabled and build explanations."""
    with torch.no_grad():
        val, trace = kb.query(formula_str, trace=True, forall_p=forall_p, exists_p=exists_p)
    scalar_val: float | None = float(val.tensor.item()) if val.tensor.numel() == 1 else None
    verdict = compute_verdict(scalar_val, q=q) if scalar_val is not None else "TENSOR"
    kb_links = collect_trace_kb_links(trace)
    walkthrough = explain_trace_plain_english(trace, verdict=verdict, q=q)
    return {
        "query": formula_str,
        "value": scalar_val,
        "tensor": val.tensor.detach().cpu().tolist(),
        "free_vars": list(val.free_vars),
        "shape": list(val.tensor.shape),
        "verdict": verdict,
        "trace": trace,
        "kb_links": kb_links,
        "walkthrough": walkthrough,
    }


def collect_trace_kb_links(trace: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Aggregate deduplicated given facts, learned atoms, and related rules across all trace nodes."""
    given_facts: list[str] = []
    seen_facts: set[str] = set()
    rules: list[str] = []
    seen_rules: set[str] = set()
    atoms: list[dict[str, Any]] = []

    for rec in trace:
        links = rec.get("kb_links") or {}
        for f_str in links.get("facts", []):
            if f_str not in seen_facts:
                seen_facts.add(f_str)
                given_facts.append(f_str)
        for r_str in links.get("rules", []):
            if r_str not in seen_rules:
                seen_rules.add(r_str)
                rules.append(r_str)
        if rec.get("kind") == "atom":
            atoms.append({
                "text": rec.get("text", ""),
                "value": rec.get("value"),
                "free_vars": rec.get("free_vars", []),
                "has_given_fact": bool(links.get("facts")),
            })
    return {
        "facts": given_facts,
        "rules": rules,
        "atoms": atoms,
    }


def format_trace_value(val: Any) -> str:
    """Format a trace record's scalar, short list, or summary dictionary cleanly for display."""
    if isinstance(val, (int, float)):
        return f"{float(val):.4f}"
    if isinstance(val, list):
        if len(val) <= 6 and all(isinstance(v, (int, float)) for v in val):
            return "[" + ", ".join(f"{float(v):.3f}" for v in val) + "]"
        flat: list[float] = []
        for item in val:
            if isinstance(item, list):
                flat.extend(float(x) for x in item)
            elif isinstance(item, (int, float)):
                flat.append(float(item))
        if flat:
            return f"tensor(n={len(flat)}, mean={sum(flat)/len(flat):.4f}, min={min(flat):.4f}, max={max(flat):.4f})"
        return f"list(len={len(val)})"
    if isinstance(val, dict) and "mean" in val:
        return (
            f"mean={val['mean']:.4f}, min={val['min']:.4f}, "
            f"max={val['max']:.4f}, n={val['n']}"
        )
    return str(val)


def explain_trace_plain_english(
    trace: list[dict[str, Any]],
    verdict: str = "",
    q: float = 0.75,
) -> str:
    """Generate a deterministic one-paragraph plain-English walk-through from the trace (no LLM)."""
    if not trace:
        return "No trace records were generated."

    by_id = {rec["id"]: rec for rec in trace}
    root = by_id[0]
    kind = root.get("kind", "")
    op = root.get("operator", "")
    params = root.get("params") or {}
    val_str = format_trace_value(root.get("value"))

    parts: list[str] = []
    if kind == "forall":
        p_val = params.get("p", "?")
        parts.append(
            f"The query `{root['text']}` is a universal statement evaluated over the domain using "
            f"`{op}` (smooth minimum with exponent `p = {p_val}`)."
        )
    elif kind == "exists":
        p_val = params.get("p", "?")
        parts.append(
            f"The query `{root['text']}` is an existential statement evaluated using `{op}` "
            f"(smooth maximum with exponent `p = {p_val}`)."
        )
    elif kind == "atom":
        parts.append(
            f"The query `{root['text']}` directly evaluates the learned predicate `{root['text']}` "
            f"on its grounded embedding(s)."
        )
    else:
        parts.append(
            f"The query `{root['text']}` applies `{op}` (`{root.get('formula', '')}`) at the root."
        )

    child_ids = root.get("inputs") or []
    if child_ids:
        child_desc = []
        for cid in child_ids:
            ch = by_id.get(cid)
            if ch is not None:
                child_desc.append(
                    f"`{ch['text']}` via `{ch['operator']}` -> {format_trace_value(ch['value'])}"
                )
        if child_desc:
            parts.append("Its immediate sub-formula(s) evaluated to: " + "; ".join(child_desc) + ".")

    atoms = [r for r in trace if r.get("kind") == "atom"]
    if atoms:
        atom_names = []
        for a in atoms:
            t = a["text"]
            if t not in atom_names:
                atom_names.append(t)
        parts.append(f"At the leaves, it queried predicate atom(s): {', '.join(f'`{x}`' for x in atom_names[:6])}.")

    if verdict in ("TRUE", "FALSE", "UNCERTAIN"):
        parts.append(
            f"The final truth value is **{val_str}**, which yields UI verdict **{verdict}** under threshold `q = {q:.2f}`."
        )
    else:
        parts.append(f"The final output is {val_str} (free variables: {root.get('free_vars', [])}).")
    return " ".join(parts)


def trace_to_html(trace: list[dict[str, Any]]) -> str:
    """Render a nested HTML ``<details>`` tree for Streamlit (since st.expander cannot be nested)."""
    if not trace:
        return "<p>No trace records.</p>"
    by_id = {rec["id"]: rec for rec in trace}

    def render_node(node_id: int, open_default: bool) -> str:
        rec = by_id[node_id]
        text_esc = html.escape(str(rec.get("text", "")))
        kind_esc = html.escape(str(rec.get("kind", "")))
        op_esc = html.escape(str(rec.get("operator", "")))
        formula_esc = html.escape(str(rec.get("formula", "")))
        val_esc = html.escape(format_trace_value(rec.get("value")))
        shape_esc = html.escape(str(rec.get("shape", [])))
        fvars_esc = html.escape(str(rec.get("free_vars", [])))
        params_esc = html.escape(json.dumps(rec.get("params") or {}))
        guard = rec.get("guard")
        guard_html = ""
        if guard:
            guard_html = (
                f"<div><b>Guard:</b> <code>{html.escape(str(guard.get('text', '')))}</code> "
                f"(kept {guard.get('kept')}/{guard.get('total')})</div>"
            )
        links = rec.get("kb_links") or {}
        facts = links.get("facts") or []
        rules = links.get("rules") or []
        links_html = ""
        if facts or rules:
            links_html = (
                f"<div><b>KB links:</b> {len(facts)} given fact(s), {len(rules)} related rule(s)</div>"
            )

        children_ids = rec.get("inputs") or []
        inputs_html = ""
        if children_ids:
            inp_parts = []
            for cid in children_ids:
                ch = by_id.get(cid)
                if ch is not None:
                    inp_parts.append(
                        f"#{cid} <code>{html.escape(str(ch.get('text', '')))}</code>={html.escape(format_trace_value(ch.get('value')))}"
                    )
            if inp_parts:
                inputs_html = f"<div><b>Inputs:</b> {'; '.join(inp_parts)}</div>"

        children_html = "".join(render_node(cid, open_default=False) for cid in children_ids)
        open_attr = " open" if open_default else ""
        return (
            f"<details{open_attr} style='margin-left:14px; border-left:2px solid #cbd5e1; padding-left:10px; margin-top:6px;'>"
            f"<summary style='cursor:pointer; font-family:monospace; padding:3px 0;'>"
            f"<b>[{kind_esc}]</b> {text_esc} &rarr; <b>{val_esc}</b></summary>"
            f"<div style='font-size:0.88em; color:#334155; margin:4px 0 6px 6px;'>"
            f"<div><b>Operator:</b> {op_esc} | <b>Formula:</b> <code>{formula_esc}</code></div>"
            f"<div><b>Params:</b> <code>{params_esc}</code> | <b>Free vars:</b> <code>{fvars_esc}</code> | <b>Shape:</b> <code>{shape_esc}</code></div>"
            f"{inputs_html}{guard_html}{links_html}"
            f"</div>"
            f"{children_html}"
            f"</details>"
        )

    return render_node(0, open_default=True)


def trace_to_graphviz(trace: list[dict[str, Any]]) -> str:
    """Build a Graphviz DOT string representing the evaluated trace tree."""
    if not trace:
        return "digraph Trace { empty [label=\"Empty trace\"]; }"

    lines = [
        "digraph Trace {",
        '  rankdir=TB;',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10];',
    ]
    kind_colors = {
        "atom": "#e0f2fe",
        "not": "#fef3c7",
        "and": "#dcfce7",
        "or": "#dcfce7",
        "implies": "#ede9fe",
        "iff": "#ede9fe",
        "forall": "#fee2e2",
        "exists": "#ffedd5",
    }
    for rec in trace:
        nid = rec["id"]
        kind = str(rec.get("kind", ""))
        fill = kind_colors.get(kind, "#f1f5f9")
        text = str(rec.get("text", "")).replace('"', '\\"')
        if len(text) > 46:
            text = text[:43] + "..."
        val_s = format_trace_value(rec.get("value")).replace('"', '\\"')
        if len(val_s) > 38:
            val_s = val_s[:35] + "..."
        op = str(rec.get("operator", "")).replace('"', '\\"')
        label = f"[{kind}] {text}\\n{op}\\nval: {val_s}"
        lines.append(f'  n{nid} [label="{label}", fillcolor="{fill}"];')
        for cid in rec.get("inputs") or []:
            lines.append(f"  n{nid} -> n{cid};")
    lines.append("}")
    return "\n".join(lines)


def trace_value_table(rec: dict[str, Any]) -> pd.DataFrame | None:
    """Convert a 1-D or 2-D trace tensor (e.g. over 14 people a..n) into a labeled DataFrame."""
    raw = rec.get("table") if "table" in rec else rec.get("value")
    fvars = rec.get("free_vars") or []
    if not isinstance(raw, list):
        return None
    if len(fvars) == 1 and len(raw) == len(PEOPLE) and all(isinstance(x, (int, float)) for x in raw):
        return pd.DataFrame({"person": PEOPLE, "value": [round(float(x), 4) for x in raw]})
    if len(fvars) == 2 and len(raw) == len(PEOPLE) and all(isinstance(row, list) and len(row) == len(PEOPLE) for row in raw):
        df = pd.DataFrame(raw, index=PEOPLE, columns=PEOPLE)
        return df.round(4)
    if all(isinstance(x, (int, float)) for x in raw):
        return pd.DataFrame({"index": list(range(len(raw))), "value": [round(float(x), 4) for x in raw]})
    return None


def load_digit_cnn(
    ckpt_path: Path = REPO_ROOT / "checkpoints" / "digit_cnn_best.pt",
) -> tuple[DigitCNN, dict[str, Any]]:
    """Load ``DigitCNN`` on CPU with ``torch.load(..., weights_only=True)``."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint '{ckpt_path}'. Follow kaggle/README_KAGGLE.md and run `python experiments/aggregate_exp3.py`."
        )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = DigitCNN()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {
        "setting": ckpt.get("setting", "ltn_schedule_3000"),
        "seed": ckpt.get("seed"),
        "final": ckpt.get("final", {}),
    }
    return model, meta


def load_mnist_test_offline(
    mnist_root: Path = REPO_ROOT / "data",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load MNIST test images ``(10000, 1, 28, 28)`` and labels offline (``download=False``)."""
    raw_dir = mnist_root / "MNIST" / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Offline MNIST directory '{raw_dir}' not found. Run `python scripts/download_data.py` first."
        )
    ds = datasets.MNIST(root=str(mnist_root), train=False, download=False)
    imgs = ds.data.unsqueeze(1).float() / 255.0
    labels = ds.targets.long()
    return imgs, labels


@torch.no_grad()
def evaluate_digit_addition_pair(
    model: DigitCNN,
    img_x: torch.Tensor,
    img_y: torch.Tensor,
    target_sum: int,
    p_exists: float = 6.0,
    eps: float = 1e-4,
) -> dict[str, Any]:
    """Evaluate guarded ``exists d1, d2 [d1 + d2 = n]: digit(x, d1) & digit(y, d2)`` for one image pair."""
    px = model.probs(img_x.unsqueeze(0)).squeeze(0)  # (10,)
    py = model.probs(img_y.unsqueeze(0)).squeeze(0)  # (10,)

    conj_grid = op_and(px.unsqueeze(1), py.unsqueeze(0), eps=eps)  # (10, 10)
    d = torch.arange(10)
    mask = (d.unsqueeze(1) + d.unsqueeze(0)) == int(target_sum)

    truth_val = float(
        exists_masked(conj_grid.unsqueeze(0), mask.unsqueeze(0), dim=(1, 2), p=p_exists, eps=eps).item()
    )

    valid_pairs: list[dict[str, Any]] = []
    for d1 in range(10):
        d2 = int(target_sum) - d1
        if 0 <= d2 <= 9:
            valid_pairs.append({
                "d1": d1,
                "d2": d2,
                "digit(x, d1)": float(px[d1].item()),
                "digit(y, d2)": float(py[d2].item()),
                "T'_P(x, y)": float(conj_grid[d1, d2].item()),
            })
    valid_pairs.sort(key=lambda r: r["T'_P(x, y)"], reverse=True)
    best_pair = valid_pairs[0] if valid_pairs else None

    return {
        "probs_x": px.cpu().tolist(),
        "probs_y": py.cpu().tolist(),
        "pred_d1": int(px.argmax().item()),
        "pred_d2": int(py.argmax().item()),
        "target_sum": int(target_sum),
        "p_exists": float(p_exists),
        "valid_pairs": valid_pairs,
        "best_pair": best_pair,
        "exists_truth": truth_val,
    }


def load_json_file(path: Path) -> dict[str, Any]:
    """Load a JSON artifact from disk."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
