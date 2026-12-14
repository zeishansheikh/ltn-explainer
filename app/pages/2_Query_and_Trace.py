"""Query & Trace page for the Smokers-Friends-Cancer KnowledgeBase."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from app.backend import (
    EXAMPLE_QUERIES,
    TRACE_DISCLAIMER,
    format_trace_value,
    run_smokers_query,
    trace_to_graphviz,
    trace_to_html,
    trace_value_table,
)
from app.ui_shared import get_smokers_resources, render_sidebar
from experiments.exp2_smokers import PEOPLE
from ltn_mini.parser import ParseError

st.set_page_config(page_title="Query & Trace (Smokers)", page_icon="🔍", layout="wide")
render_sidebar()

st.title("Query & Trace — Smokers-Friends-Cancer")
st.info(TRACE_DISCLAIMER)

try:
    _model, kb, meta = get_smokers_resources()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

if "query_text" not in st.session_state:
    st.session_state["query_text"] = EXAMPLE_QUERIES["phi1: Cancer(p) -> Smokes(p)"]

ex_choice = st.selectbox("Example queries", list(EXAMPLE_QUERIES.keys()))
if st.button("Load selected example"):
    st.session_state["query_text"] = EXAMPLE_QUERIES[ex_choice]

with st.expander("Optional Query Builder (assemble formal syntax from dropdowns)", expanded=False):
    b_col1, b_col2, b_col3, b_col4 = st.columns(4)
    quant_kind = b_col1.selectbox("Quantifier", ["none", "forall", "exists"])
    q_var = b_col2.selectbox("Quantified variable", ["x", "y", "p", "q"])
    pred_left = b_col3.selectbox("Left predicate", ["Smokes", "Cancer", "Friends"])
    arg_left = b_col4.selectbox("Left arg (or pair)", PEOPLE + ["x", "y", "p", "q"])

    b_col5, b_col6, b_col7 = st.columns(3)
    conn = b_col5.selectbox("Connective", ["none", "->", "&", "|", "<->"])
    pred_right = b_col6.selectbox("Right predicate", ["Cancer", "Smokes", "Friends"])
    arg_right = b_col7.selectbox("Right arg", ["x", "y", "p", "q"] + PEOPLE)

    def _build_atom(pred: str, arg: str) -> str:
        if pred == "Friends":
            other = "y" if arg in ("x", "p") else ("q" if arg == "p" else ("b" if arg == "a" else "a"))
            return f"Friends({arg}, {other})"
        return f"{pred}({arg})"

    built_body = _build_atom(pred_left, arg_left)
    if conn != "none":
        built_body = f"{built_body} {conn} {_build_atom(pred_right, arg_right)}"
    built_formula = built_body if quant_kind == "none" else f"{quant_kind} {q_var}: {built_body}"
    st.code(built_formula, language="text")
    if st.button("Use built formula"):
        st.session_state["query_text"] = built_formula

query_input = st.text_input("Formal LTN query", key="query_text")

ctrl1, ctrl2 = st.columns(2)
forall_p = ctrl1.slider("Query forall exponent p (SPEC Sec. 5 default = 5)", 1.0, 10.0, 5.0, 0.5)
threshold_q = ctrl2.slider("Verdict threshold q (UI convention, not paper)", 0.51, 0.99, 0.75, 0.01)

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

# (a) Final truth value and verdict
m1, m2, m3 = st.columns(3)
if result["value"] is not None:
    m1.metric("Final Truth Value", f"{result['value']:.4f}")
else:
    m1.metric("Output Shape", str(result["shape"]))
m2.metric("Verdict (UI convention)", result["verdict"])
m3.caption(
    f"UI convention: `>= {threshold_q:.2f}` TRUE, `<= {1.0 - threshold_q:.2f}` FALSE, else UNCERTAIN. "
    f"(Model seed={meta.get('seed')})"
)

# (d) Plain-English walkthrough
st.subheader("Plain-English Walk-Through")
st.write(result["walkthrough"])

# (c) Facts and rules involved
st.subheader("Facts and Rules Involved (KB Links)")
links = result["kb_links"]
lc1, lc2 = st.columns(2)
with lc1:
    st.markdown("**Facts / Atom Groundings**")
    if links["facts"]:
        for f_str in links["facts"]:
            st.markdown(f"- {f_str}")
    else:
        st.caption("No fixed `[given]` KB facts matched this predicate/constant combination directly.")
    for atom in links["atoms"]:
        status_tag = "`[given fact match]`" if atom["has_given_fact"] else "`[learned value]`"
        st.markdown(f"- Atom `{atom['text']}` -> `{format_trace_value(atom['value'])}` {status_tag}")
with lc2:
    st.markdown("**Related KB Rules**")
    if links["rules"]:
        for r_str in links["rules"]:
            st.markdown(f"- {r_str}")
    else:
        st.caption("No KB rules referenced the queried predicate(s).")

# (b) Trace Tree (HTML nested <details> + node inspector + Graphviz diagram)
st.subheader("Trace Tree (Step-by-Step)")
st.markdown(trace_to_html(result["trace"]), unsafe_allow_html=True)

with st.expander("Inspect Individual Trace Node & Tensor Table", expanded=False):
    node_options = {
        f"#{rec['id']} [{rec['kind']}] {rec['text']}": rec for rec in result["trace"]
    }
    chosen_label = st.selectbox("Select trace node", list(node_options.keys()))
    chosen_rec = node_options[chosen_label]
    st.json({k: v for k, v in chosen_rec.items() if k != "table"})
    tbl = trace_value_table(chosen_rec)
    if tbl is not None:
        st.dataframe(tbl, width="stretch")

with st.expander("Trace Diagram (Graphviz)", expanded=True):
    st.graphviz_chart(trace_to_graphviz(result["trace"]))
