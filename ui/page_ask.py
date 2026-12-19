"""Ask CiteSure: the chat, with the agent's work shown step by step."""

from __future__ import annotations

import uuid

import streamlit as st

from app.config import get_settings
from app.generator import VERSIONS
from app.graph import PIPELINE, answer, record_feedback
from ui.common import check_badges, show_citations, show_steps, show_tool_calls, sidebar_status, trace_link

sidebar_status()
settings = get_settings()

st.title("💬 Ask CiteSure")
st.caption(
    "Ask about the papers in the library. Every factual sentence must end with a citation like [P03:c02]; "
    "if the papers don't say, CiteSure should say so instead of guessing."
)

if "session_id" not in st.session_state:
    st.session_state.session_id = f"sess_{uuid.uuid4().hex[:8]}"
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.markdown("### Agent version")
    version = st.radio(
        "Which version answers?",
        list(VERSIONS),
        index=list(VERSIONS).index(settings.app_version) if settings.app_version in VERSIONS else 1,
        format_func=lambda v: VERSIONS[v]["label"],
        help="v1 is deliberately naive so the evals have something to catch.",
    )
    show_work = st.toggle("Show what the agent did", value=True)
    st.markdown("### Try these")
    examples = [
        "What recall at 6 did section-aware chunking reach?",
        "How much did correct abstention improve with the abstaining prompt?",
        "By how much did recall at 6 improve with section-aware chunking?",
        "Which papers are in the library?",
        "What does chunk P02:c03 report as the judge's true negative rate?",
        "Which GPU cluster was used to train the reranker?",
    ]
    for ex in examples:
        if st.button(ex, width="stretch"):
            st.session_state.pending = ex
    if st.button("Clear chat", type="secondary"):
        st.session_state.history = []

with st.expander("How an answer is made", expanded=False):
    for i, (name, desc) in enumerate(PIPELINE, 1):
        st.markdown(f"{i}. **{name}**: {desc}")
    st.markdown("Plan and act repeat until the planner stops (at most 3 rounds). Then cheap guardrails score the answer "
                "and the tool calls, and every step and tool call is written to the event log and the trace.")


def render_run(entry: dict, idx: int) -> None:
    run = entry["run"]
    with st.chat_message("assistant"):
        st.markdown(run["answer"])
        st.caption(
            f"{VERSIONS[run['app_version']]['label']} · {run['latency_ms']} ms · "
            f"{run['tokens']} tokens · ${run['cost_usd']:.4f} · {run['mode']} mode"
        )
        st.markdown("Answer checks: " + check_badges({k: v for k, v in run["scores"].items() if not k.startswith("tool_")}))
        if run["dropped_citations"]:
            st.warning(f"The check step removed citations to unretrieved chunks: {', '.join(run['dropped_citations'])}")
        show_citations(run["answer"], run["retrieved"])
        if show_work:
            st.markdown(f"**Tools the agent called** ({len(run['tool_calls'])})")
            show_tool_calls(run["tool_calls"], run["scores"])
            st.markdown("**What the agent did, step by step**")
            show_steps(run["steps"])
        trace_link(run.get("trace_url"), run["run_id"])

        fb = entry.get("feedback")
        if fb is None:
            c1, c2, c3 = st.columns([1, 1, 6])
            comment = c3.text_input("Optional comment", key=f"c_{idx}", label_visibility="collapsed",
                                    placeholder="What was wrong? (optional)")
            if c1.button("👍", key=f"up_{idx}"):
                record_feedback(run["run_id"], 1, comment, run.get("trace_url"), run.get("trace_id"))
                entry["feedback"] = 1
                st.rerun()
            if c2.button("👎", key=f"down_{idx}"):
                record_feedback(run["run_id"], 0, comment, run.get("trace_url"), run.get("trace_id"))
                entry["feedback"] = 0
                st.rerun()
        else:
            st.caption("Thanks, feedback saved to the trace." if fb else
                       "Saved as a thumbs-down. It will show up on the Trace a run page and in the weekly review.")


for i, entry in enumerate(st.session_state.history):
    with st.chat_message("user"):
        st.markdown(entry["question"])
    render_run(entry, i)

question = st.chat_input("Ask about the papers…") or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.status("Working…", expanded=show_work) as status:
        try:
            run = answer(question, version=version, session_id=st.session_state.session_id)
        except Exception as exc:  # show the failure, it is also in the event log
            status.update(label="The run failed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            st.info("The failure was written to the event log as run.failed. Open **Trace a run** to inspect it.")
            st.stop()
        for step in run.steps:
            st.write(f"✔ {step.name}: {step.summary}")
        status.update(label="Done", state="complete", expanded=False)
    st.session_state.history.append({"question": question, "run": run.model_dump(mode="json"), "feedback": None})
    st.rerun()
