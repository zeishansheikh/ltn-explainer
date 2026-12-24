"""Query & Trace page for the Smokers-Friends-Cancer KnowledgeBase."""

from __future__ import annotations

import html
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import altair as alt
import streamlit as st

from app.backend import (
    EXAMPLE_QUERIES,
    format_trace_value,
    run_smokers_query,
    trace_to_graphviz,
    trace_to_html,
    trace_value_table,
)
from app.ui_shared import (
    get_smokers_resources,
    render_disclaimer_banner,
    render_page_header,
    render_sidebar,
)
from experiments.exp2_smokers import PEOPLE
from ltn_mini.parser import ParseError

st.set_page_config(page_title="Query & Trace (Smokers)", page_icon="🔍", layout="wide")
render_sidebar()

render_page_header(
    "Query & Trace Studio — Smokers-Friends-Cancer",
    "Evaluate any formal Real Logic query on the trained KB and inspect every operator, truth value, and linked rule.",
    badge="Interactive Symbolic Trace",
)
render_disclaimer_banner()

try:
    _model, kb, meta = get_smokers_resources()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if "query_text" not in st.session_state:
    st.session_state["query_text"] = EXAMPLE_QUERIES["phi1: Cancer(p) -> Smokes(p)"]


def _set_query(formula: str) -> None:
    st.session_state["query_text"] = formula


# ---- Query Composer & Controls ----
with st.container(border=True):
    q_col1, q_col2 = st.columns([5, 1], vertical_alignment="bottom")
    query_input = q_col1.text_input(
        "Enter Formal LTN Query (type here and press Enter or click Evaluate)",
        key="query_text",
        placeholder="e.g. forall x: Smokes(x) -> Cancer(x)",
        help="Allowed predicates: Smokes(x), Cancer(x), Friends(x, y) | Constants: a..n | Variables: x, y, p, q",
    )
    eval_clicked = q_col2.button("Evaluate", type="primary", width="stretch")

    quick_presets = [
        ("φ₁: Cancer → Smokes", EXAMPLE_QUERIES["phi1: Cancer(p) -> Smokes(p)"]),
        ("φ₂: Cancer → Friends", EXAMPLE_QUERIES["phi2: (Cancer(p) | Cancer(q)) -> Friends(p, q)"]),
        ("Rule: Smokes → Cancer", EXAMPLE_QUERIES["Rule: forall x: Smokes(x) -> Cancer(x)"]),
        ("∃y Friends(a, y)", EXAMPLE_QUERIES["Existential: exists y: Friends(a, y)"]),
        ("Fact: Smokes(a)", EXAMPLE_QUERIES["Fact: Smokes(a)"]),
        ("False: Cancer(b)", EXAMPLE_QUERIES["False statement: Cancer(b)"]),
    ]
    p_cols = st.columns(len(quick_presets))
    for col, (label, formula) in zip(p_cols, quick_presets):
        col.button(label, key=f"preset_{label}", width="stretch", on_click=_set_query, args=(formula,))

    with st.expander("Examples, Parameters (p, q) & Visual Query Builder", expanded=False):
        ex_col1, ex_col2 = st.columns([3, 1])
        ex_choice = ex_col1.selectbox("All example queries", list(EXAMPLE_QUERIES.keys()), label_visibility="collapsed")
        ex_col2.button(
            "Load selected example",
            width="stretch",
            on_click=_set_query,
            args=(EXAMPLE_QUERIES[ex_choice],),
        )

        ctrl1, ctrl2 = st.columns(2)
        forall_p = ctrl1.slider("Query forall exponent p (SPEC §5 default = 5)", 1.0, 10.0, 5.0, 0.5)
        threshold_q = ctrl2.slider("Verdict threshold q (UI convention, not paper)", 0.51, 0.99, 0.75, 0.01)

        st.divider()
        st.markdown("**Visual Query Builder (assemble formal syntax from dropdowns)**")
        b_col1, b_col2, b_col3, b_col4, b_col5 = st.columns(5)
        quant_kind = b_col1.selectbox("Quantifier", ["none", "forall", "exists"])
        q_var = b_col2.selectbox("Quantified var", ["x", "y", "p", "q"])
        neg_left = b_col3.checkbox("Negate left (~)")
        pred_left = b_col4.selectbox("Left predicate", ["Smokes", "Cancer", "Friends"])
        arg_left = b_col5.selectbox("Left arg", PEOPLE + ["x", "y", "p", "q"])

        b_col6, b_col7, b_col8, b_col9 = st.columns(4)
        conn = b_col6.selectbox("Connective", ["none", "->", "&", "|", "<->"])
        neg_right = b_col7.checkbox("Negate right (~)")
        pred_right = b_col8.selectbox("Right predicate", ["Cancer", "Smokes", "Friends"])
        arg_right = b_col9.selectbox("Right arg", ["x", "y", "p", "q"] + PEOPLE)

        def _pair_partner(arg: str) -> str:
            partner_map = {"x": "y", "y": "x", "p": "q", "q": "p", "a": "b"}
            return partner_map.get(arg, "a")

        def _build_atom(pred: str, arg: str, negated: bool) -> str:
            atom = f"Friends({arg}, {_pair_partner(arg)})" if pred == "Friends" else f"{pred}({arg})"
            return f"~{atom}" if negated else atom

        built_body = _build_atom(pred_left, arg_left, neg_left)
        if conn != "none":
            built_body = f"{built_body} {conn} {_build_atom(pred_right, arg_right, neg_right)}"
        built_formula = built_body if quant_kind == "none" else f"{quant_kind} {q_var}: {built_body}"
        st.code(built_formula, language="text")
        st.button("Use built formula", on_click=_set_query, args=(built_formula,))

# ---- Evaluate Query ----
try:
    result = run_smokers_query(kb, query_input, forall_p=forall_p, exists_p=6.0, q=threshold_q)
except ParseError as exc:
    st.error(
        f"Parse / symbol error: {exc}\n\n"
        "Examples of valid formal syntax: `Smokes(a)`, `Friends(a, b)`, "
        "`forall x: Smokes(x) -> Cancer(x)`, `exists y: Friends(a, y)`."
    )
    st.stop()
except Exception as exc:
    st.error(f"Evaluation error: {exc}")
    st.stop()

if eval_clicked:
    val_toast = f"{result['value']:.4f}" if result["value"] is not None else f"shape {result['shape']}"
    st.toast(f"Evaluated → {result['verdict']} ({val_toast})")

# ---- Result Hero Banner & Truth Gauge ----
verdict = result["verdict"]
verdict_styles = {
    "TRUE": ("#ECFDF5", "#A7F3D0", "#065F46", "#10B981", "ltn-pill-true"),
    "FALSE": ("#FFF1F2", "#FECDD3", "#9F1239", "#F43F5E", "ltn-pill-false"),
    "UNCERTAIN": ("#FFFBEB", "#FDE68A", "#92400E", "#F59E0B", "ltn-pill-uncertain"),
    "TENSOR": ("#EEF2FF", "#C7D2FE", "#3730A3", "#6366F1", "ltn-pill-tensor"),
}
bg_c, bd_c, fg_c, bar_c, pill_cls = verdict_styles.get(
    verdict, ("#F8FAFC", "#E2E8F0", "#0F172A", "#2563EB", "ltn-pill-neutral")
)

scalar_val = result["value"]
val_display = f"{scalar_val:.4f}" if scalar_val is not None else f"Tensor {result['shape']}"
pct_width = f"{max(0.0, min(100.0, scalar_val * 100.0)):.1f}%" if scalar_val is not None else "0%"

st.markdown(
    f"""
    <div style="background:{bg_c}; border:1px solid {bd_c}; border-radius:14px; padding:18px 22px; margin:12px 0;">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px;">
            <div>
                <div style="font-size:0.75rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:{fg_c};">
                    Evaluated Query
                </div>
                <div style="font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:1.05rem; font-weight:700; color:#0F172A; margin-top:3px;">
                    {html.escape(result['query'])}
                </div>
            </div>
            <div style="text-align:right;">
                <span class="ltn-pill {pill_cls}" style="font-size:0.85rem; padding:4px 12px;">VERDICT: {html.escape(verdict)}</span>
                <div style="font-size:1.8rem; font-weight:800; color:#0F172A; margin-top:4px;">{html.escape(val_display)}</div>
            </div>
        </div>
        <div style="margin-top:12px; background:#FFFFFF; border:1px solid {bd_c}; border-radius:999px; height:10px; overflow:hidden;">
            <div style="width:{pct_width}; background:{bar_c}; height:100%;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.78rem; color:#475569; margin-top:6px;">
            <span>0.00 (False &le; {1.0 - threshold_q:.2f})</span>
            <span>UI threshold q = {threshold_q:.2f} · Query forall p = {forall_p:.1f} · Model seed = {meta.get('seed')}</span>
            <span>1.00 (True &ge; {threshold_q:.2f})</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---- Plain-English Walk-Through ----
with st.container(border=True):
    st.markdown("#### Plain-English Walk-Through")
    st.markdown(result["walkthrough"])

st.write("")

# ---- Tabbed Explanation Workspace ----
tab_tree, tab_dag, tab_kb, tab_inspector = st.tabs([
    "Trace Tree (Step-by-Step)",
    "Trace Diagram (Graphviz)",
    "KB Links (Facts & Rules)",
    "Node & Tensor Inspector",
])

with tab_tree:
    st.caption("Click any node to expand or collapse sub-formulas. Color badges indicate operator family.")
    st.markdown(trace_to_html(result["trace"]), unsafe_allow_html=True)

with tab_dag:
    with st.container(border=True):
        st.caption("Top-down computation graph from root query to leaf predicate groundings.")
        st.graphviz_chart(trace_to_graphviz(result["trace"]), width="stretch")

with tab_kb:
    links = result["kb_links"]
    lc1, lc2 = st.columns(2)
    with lc1:
        with st.container(border=True):
            st.markdown("#### Facts & Atom Groundings")
            if links["facts"]:
                st.markdown("**Matched `[given]` KB Facts**")
                for f_str in links["facts"]:
                    st.markdown(f"- `{f_str}`")
            else:
                st.caption("No fixed `[given]` KB facts matched this predicate/constant combination directly.")

            st.markdown("**Evaluated Leaf Atoms**")
            for atom in links["atoms"]:
                badge = "given fact match" if atom["has_given_fact"] else "learned value"
                pill = "ltn-pill-true" if atom["has_given_fact"] else "ltn-pill-neutral"
                st.markdown(
                    f"<div style='padding:5px 0; border-bottom:1px solid #F1F5F9;'>"
                    f"<code>{html.escape(atom['text'])}</code> &rarr; "
                    f"<strong>{html.escape(format_trace_value(atom['value']))}</strong> "
                    f"<span class='ltn-pill {pill}'>{badge}</span></div>",
                    unsafe_allow_html=True,
                )

    with lc2:
        with st.container(border=True):
            st.markdown("#### Related KB Rules")
            if links["rules"]:
                for r_str in links["rules"]:
                    st.markdown(f"- `{r_str}`")
            else:
                st.caption("No KB rules referenced the queried predicate(s).")

with tab_inspector:
    node_options = {
        f"#{rec['id']} [{rec['kind']}] {rec['text']}": rec for rec in result["trace"]
    }
    chosen_label = st.selectbox("Select trace node", list(node_options.keys()))
    chosen_rec = node_options[chosen_label]

    ic1, ic2, ic3, ic4 = st.columns(4)
    ic1.metric("Kind", str(chosen_rec.get("kind", "")).upper())
    ic2.metric("Value", format_trace_value(chosen_rec.get("value")))
    ic3.metric("Free Vars", ", ".join(chosen_rec.get("free_vars") or []) or "none")
    ic4.metric("Shape", str(chosen_rec.get("shape", [])))

    st.caption(f"Operator: **{chosen_rec.get('operator')}** · Formula: `{chosen_rec.get('formula')}`")

    tbl = trace_value_table(chosen_rec)
    if tbl is not None:
        st.dataframe(tbl, width="stretch")
        if list(tbl.columns) == ["person", "value"]:
            bar = (
                alt.Chart(tbl)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2563EB")
                .encode(
                    x=alt.X("person:N", title="Person", sort=PEOPLE),
                    y=alt.Y("value:Q", title="Truth Value", scale=alt.Scale(domain=[0, 1])),
                    tooltip=["person:N", alt.Tooltip("value:Q", format=".4f")],
                )
                .properties(height=240)
            )
            st.altair_chart(bar, width="stretch")

    with st.expander("Raw Trace Node JSON", expanded=False):
        st.json({k: v for k, v in chosen_rec.items() if k != "table"})
