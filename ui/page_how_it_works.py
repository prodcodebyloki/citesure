"""How it works: the whole system on one page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.events import EVENT_TYPES
from app.graph import PIPELINE
from app.tools import TOOLS
from ui.common import check_help_table, sidebar_status

sidebar_status()
st.title("🧭 How CiteSure works")
st.markdown(
    "CiteSure is two things: a small agent that answers questions about research papers with a citation "
    "after every claim, and the **eval system** around it that tells you when it is wrong, why, and whether a fix "
    "is safe to ship."
)

st.subheader("The whole system")
st.graphviz_chart(
    """
digraph G {
  rankdir=LR; compound=true; node [shape=box, style="rounded,filled", fillcolor="#f4f6fb", fontname="Helvetica", fontsize=11];
  edge [fontname="Helvetica", fontsize=9];

  subgraph cluster_app { label="1. The app users see"; style=rounded; color="#4c6ef5";
    user [label="Researcher\n(Streamlit chat)", fillcolor="#e7f5ff"];
    plan [label="plan\n(pick next tools\nor stop)"];
    act [label="act: run tools\nsearch_papers · get_chunk\nlist_papers · calculator"];
    generate [label="generate\n(stub or GPT)"];
    check [label="check\n(drop unretrieved\ncitations)"];
    user -> plan -> act; act -> plan [label="loop ≤3"]; plan -> generate -> check -> user;
  }

  subgraph cluster_obs { label="2. Watching it in production"; style=rounded; color="#2b8a3e";
    events [label="Event log\nruns/events.jsonl"];
    langfuse [label="Langfuse trace\n(spans, cost, scores)"];
    guard [label="Inline guardrails\n(format, exists, numbers)"];
    online [label="Online LLM judge\non 20% of traces"];
    feedback [label="Thumbs up/down"];
    review [label="Weekly review queue"];
  }

  subgraph cluster_gate { label="3. Pre-launch gate"; style=rounded; color="#e67700";
    golden [label="Golden dataset\ndata/golden.jsonl", fillcolor="#fff4e6"];
    evals [label="Answer checks, tool\nchecks, binary judges"];
    ci [label="CI gate on every PR\n(smoke split)"];
    deploy [label="Deploy\n(Streamlit Cloud)"];
  }

  check -> events [style=dashed]; check -> langfuse [style=dashed]; check -> guard [style=dashed];
  langfuse -> online; user -> feedback; feedback -> review; online -> review; guard -> review;
  review -> golden [label="confirmed failures\nbecome new cases", color="#c92a2a", fontcolor="#c92a2a", penwidth=2];
  golden -> evals -> ci -> deploy -> user [label="new version"];
}
""",
    width="stretch",
)
st.caption("The red arrow is the loop that keeps the evals honest: every real failure becomes a test the next change must pass.")

st.subheader("What the agent does on each question")
for i, (name, desc) in enumerate(PIPELINE, 1):
    st.markdown(f"**{i}. {name}**: {desc}")
st.markdown(
    "Each step is timed and recorded three ways: a step card in the chat (\"What the agent did\"), an event in "
    "`runs/events.jsonl`, and a span in the Langfuse trace when Langfuse keys are set."
)

st.subheader("The agent's tools")
st.dataframe(pd.DataFrame([{"tool": t.name, "what it does": t.description,
                            "arguments": ", ".join(t.args_model.model_fields) or "none"} for t in TOOLS.values()]),
             hide_index=True, width="stretch")
st.markdown(
    "Every call is validated against a typed argument model before it runs, recorded with its result, written "
    "to the event log as `tool.called` or `tool.failed`, and traced as a Langfuse `tool` span. Five tool checks "
    "score it: **selection** (right tools), **args** (valid, expected values back), **success** (no errors), "
    "**result used** (the answer actually uses it) and **efficiency** (no wasted calls)."
)

st.subheader("Two versions, on purpose")
st.dataframe(
    pd.DataFrame(
        [
            {"version": "v1 (naive)", "tools": "always lists the library, searches top 3, never calculates",
             "prompt": "“Answer the question using the context”",
             "expected failures": "uncited claims, wrong chunk cited, answers unanswerable questions, wasted and ignored tool calls"},
            {"version": "v2 (fixed)", "tools": "search top 6; get_chunk, list_papers, calculator only when needed",
             "prompt": "cite every claim, quote first, abstain when unsupported",
             "expected failures": "fewer; some latency and cost added"},
        ]
    ),
    hide_index=True, width="stretch",
)

st.subheader("What is checked, and why")
st.dataframe(pd.DataFrame(check_help_table()), hide_index=True, width="stretch")
st.markdown(
    "Code checks run first because they are free and exact. LLM judges are binary (PASS or FAIL), one per failure "
    "mode, and calibrated against human labels before anyone trusts them (`make calibrate`)."
)

st.subheader("When an answer is wrong: from symptom to fix")
st.markdown(
    """
1. **Spot it.** A red answer or tool badge on the answer, a thumbs-down, a low online-judge score, or a failed eval case.
2. **Open the run.** Every answer has a run id and, with Langfuse on, a trace link. The **Trace a run** page replays every step: the chunks retrieved with their scores, the exact answer the model wrote before the check step, what was dropped, and every score.
3. **Find whose fault it is.** A wrong or failed tool call is a tool-use problem (planner prompt, tool schema). If the gold evidence never reached the model, it is a retrieval problem (chunking, k, embeddings, reranker). If it did, it is a generation problem (prompt or model). The page tells you which.
4. **Make it a test.** One click saves the run as a golden-case candidate. After review it joins `data/golden.jsonl` with `source: production` and a version bump.
5. **Fix and prove it.** Change the prompt or retrieval, run `make eval`, open a pull request. CI runs the smoke split; if any launch bar drops, the PR is blocked.
6. **Ship it.** Merge to main runs the full regression, Streamlit Cloud redeploys, and the dashboard on **Go live and monitor** compares the new version with the old one.
"""
)

st.subheader("Events the system records")
st.markdown("`" + "`, `".join(EVENT_TYPES) + "`")
st.caption("See docs/EVENTS.md for each event's fields and who reads it.")
