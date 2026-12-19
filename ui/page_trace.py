"""Trace a run: replay exactly what the agent did and diagnose a wrong answer."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from app import events
from app.retriever import chunk_by_id, retrieve, source_text
from app.schema import ToolCall
from evals import checks, judges, tool_checks
from ui.common import (
    CANDIDATES_PATH,
    append_jsonl,
    check_badges,
    show_citations,
    show_steps,
    show_tool_calls,
    sidebar_status,
    trace_link,
)

sidebar_status()
st.title("🔎 Trace a run")
st.caption(
    "Every answer leaves a trail in the event log (and in Langfuse when it is configured). "
    "Pick a run to see each step, find out why it went wrong, and turn it into a test."
)

all_events = events.read_events()
runs = events.completed_runs(all_events)
if not runs:
    st.info("No runs yet. Ask something on **Ask CiteSure**, or run `make simulate` to generate traffic.")
    st.stop()

feedback = {e["run_id"]: e["payload"].get("value") for e in all_events if e["type"] == "feedback.received"}
guard_fail = {}
for e in all_events:
    if e["type"] == "guardrail.failed":
        guard_fail.setdefault(e["run_id"], []).append(e["payload"].get("check"))

rows = []
for e in runs:
    p = e["payload"]
    rows.append({
        "time": e["ts"][:19].replace("T", " "),
        "run_id": e["run_id"],
        "version": p.get("version", e.get("app_version")),
        "question": p.get("question", ""),
        "status": "failed" if e["type"] == "run.failed" else ("guardrail failed" if e["run_id"] in guard_fail else "ok"),
        "abstained": p.get("abstained"),
        "feedback": {1: "👍", 0: "👎"}.get(feedback.get(e["run_id"]), ""),
        "latency_ms": p.get("latency_ms"),
    })
df = pd.DataFrame(rows)

c1, c2, c3 = st.columns(3)
show = c1.selectbox("Show", ["all runs", "guardrail failed", "thumbs-down", "abstained", "run failed"])
ver = c2.selectbox("Version", ["any"] + sorted(df["version"].dropna().unique().tolist()))
query = c3.text_input("Question contains")
view = df
if show == "guardrail failed":
    view = view[view.status == "guardrail failed"]
elif show == "thumbs-down":
    view = view[view.feedback == "👎"]
elif show == "abstained":
    view = view[view.abstained == True]  # noqa: E712
elif show == "run failed":
    view = view[view.status == "failed"]
if ver != "any":
    view = view[view.version == ver]
if query:
    view = view[view.question.str.contains(query, case=False, na=False)]

st.dataframe(view, hide_index=True, width="stretch", height=240)
if view.empty:
    st.stop()

run_id = st.selectbox("Open run", view.run_id.tolist(), format_func=lambda r: f"{r} · {df.set_index('run_id').loc[r, 'question'][:80]}")
run_events = events.events_for_run(run_id, all_events)
final = next((e for e in run_events if e["type"] in ("run.completed", "run.failed")), None)

st.divider()
if final and final["type"] == "run.failed":
    st.error(f"This run crashed: {final['payload'].get('error')}")
    st.markdown("**Event timeline**")
    st.dataframe(pd.DataFrame([{"time": e["ts"], "event": e["type"]} for e in run_events]), hide_index=True)
    st.stop()

run = final["payload"]["run"]
st.markdown(f"### “{run['question']}”")
st.markdown(run["answer"])
st.markdown("Guardrails: " + check_badges(run["scores"]))
trace_link(run.get("trace_url"), run_id)

tab_steps, tab_tools, tab_events, tab_chunks, tab_diag = st.tabs(
    ["Steps", f"Tool calls ({len(run.get('tool_calls', []))})", "Event timeline", "Retrieved chunks", "Diagnose"])

with tab_steps:
    show_steps(run["steps"])
    show_citations(run["answer"], run["retrieved"])

with tab_tools:
    show_tool_calls(run.get("tool_calls", []), run["scores"])
    st.markdown(
        "- **tool_args**: arguments passed validation (and, offline, the expected values came back)\n"
        "- **tool_success**: no call raised an error\n"
        "- **tool_result_used**: each result shows up in the answer (a cited chunk, a computed number, a listed paper)\n"
        "- **tool_efficiency**: no repeated, unneeded or excess calls\n"
        "- **tool_selection** needs to know which tools the question required, so it runs offline on golden cases "
        "(or in **Diagnose** below)."
    )
    for c in run.get("tool_calls", []):
        with st.expander(f"{c['name']} · {'ok' if c['ok'] else 'failed'} · full result"):
            st.json(c.get("result") or {"error": c.get("error")}, expanded=False)

with tab_events:
    st.dataframe(
        pd.DataFrame([{"time": e["ts"][11:23], "event": e["type"], "details": {k: v for k, v in e["payload"].items() if k != "run"}}
                      for e in run_events]),
        hide_index=True, width="stretch",
    )

with tab_chunks:
    st.dataframe(
        pd.DataFrame([{"rank": c["rank"], "chunk": c["chunk_id"], "score": c["score"], "section": c["section"],
                       "paper": c["paper_title"], "text": c["text"]} for c in run["retrieved"]]),
        hide_index=True, width="stretch",
    )

with tab_diag:
    st.markdown("Run the full checks and judges on this answer, and say whether retrieval or generation is at fault.")
    should_abstain = st.checkbox("The papers really don't answer this question (it should abstain)", value=False)
    gold = st.text_input("Gold chunk ids, if you know them (comma separated, e.g. P01:c03)")
    needed = st.multiselect("Tools this question needs, if you know (enables the selection check)",
                            ["search_papers", "get_chunk", "list_papers", "calculator"], default=[])
    if st.button("Diagnose this run", type="primary"):
        from app.schema import RetrievedChunk

        text = {c["chunk_id"]: source_text(RetrievedChunk(**c)) for c in run["retrieved"]}
        calls = [ToolCall(**c) for c in run.get("tool_calls", [])]
        ids = list(text)
        raw = next((s["outputs"].get("answer", "") for s in run["steps"] if s["name"] == "generate"), run["answer"])
        gold_ids = [g.strip() for g in gold.split(",") if g.strip()]
        support = judges.citation_support(run["answer"], text, run["abstained"])
        results = [
            checks.citation_format(run["answer"], run["abstained"]),
            checks.citation_exists(raw, ids),
            checks.number_fidelity(run["answer"], text, tool_checks.computed_numbers(calls)),
            checks.CheckResult("citation_support", support.passed, support.reason),
            checks.abstention_correct(run["abstained"], should_abstain),
        ]
        if gold_ids:
            results.append(checks.recall_at_k(ids, gold_ids))
        results.extend(tool_checks.all_tool_checks(calls, run["answer"], run["abstained"], expected=needed or None).values())
        st.dataframe(pd.DataFrame([{"check": r.name, "passed": "✅" if r.passed else "❌", "why": r.reason} for r in results]),
                     hide_index=True, width="stretch")
        if support.details:
            st.markdown(f"**Sentence by sentence** (judge: {support.method})")
            st.dataframe(pd.DataFrame([{"sentence": d.sentence, "cites": ", ".join(d.chunk_ids), "verdict": d.verdict,
                                        "rationale": d.rationale} for d in support.details]),
                         hide_index=True, width="stretch")
        failed = [r for r in results if not r.passed]
        tool_failed = [r for r in failed if r.name.startswith("tool_")]
        if tool_failed:
            st.warning("**Tool use is at fault** for: " + ", ".join(r.name for r in tool_failed)
                       + ". Look at the planner's choices on the Tool calls tab.")
        if not failed:
            st.success("Every check passes. If a user still disliked it, read the answer against the question by hand.")
        elif gold_ids:
            if not set(gold_ids) & set(ids):
                st.error("**Retrieval is at fault**: the gold evidence never reached the model. Look at chunking, k, embeddings or a reranker.")
            else:
                st.warning("**Generation is at fault**: the evidence was retrieved but the answer misused it. Look at the prompt or the model.")
        else:
            wider, _ = retrieve(run["question"], 20)
            st.info("Add the gold chunk ids to tell retrieval from generation. Top 20 candidates for reference: "
                    + ", ".join(c.chunk_id for c in wider))

    st.divider()
    st.markdown("**Turn this run into a golden-case candidate**")
    st.caption("Candidates go to data/candidates.jsonl for review. `make promote` adds reviewed ones to the golden set.")
    with st.form("candidate"):
        expected = st.text_area("Expected answer (what a correct answer says)")
        facts = st.text_input("Key facts it must contain (comma separated)")
        gold_chunks = st.text_input("Gold chunk ids (comma separated)", value=gold)
        failure_mode = st.selectbox("Failure mode", ["unsupported claim", "wrong citation", "retrieval miss",
                                                     "should have abstained", "refused answerable", "number error", "other"])
        reviewer = st.text_input("Your name (reviewer)")
        if st.form_submit_button("Save candidate"):
            gold_list = [g.strip() for g in gold_chunks.split(",") if g.strip()]
            bad = [g for g in gold_list if not chunk_by_id(g)]
            if bad:
                st.error(f"Unknown chunk ids: {', '.join(bad)}")
            elif not reviewer:
                st.error("Add a reviewer name; every golden case records who reviewed it.")
            else:
                append_jsonl(CANDIDATES_PATH, {
                    "from_run_id": run_id, "trace_url": run.get("trace_url"), "question": run["question"],
                    "bad_answer": run["answer"], "expected_answer": expected,
                    "expected_facts": [f.strip() for f in facts.split(",") if f.strip()],
                    "gold_chunk_ids": gold_list, "should_abstain": not gold_list,
                    "failure_mode": failure_mode, "reviewed_by": reviewer, "reviewed_on": date.today().isoformat(),
                    "source": "production",
                })
                st.success("Saved. It now waits on the Golden dataset page until it is promoted.")
