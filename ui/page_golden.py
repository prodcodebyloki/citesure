"""Golden dataset: how it is made, what is in it, and how it grows."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.config import get_settings
from evals.golden_quality import health, slice_counts, validate
from evals.runner import dataset_version
from ui.common import CANDIDATES_PATH, read_jsonl, sidebar_status

sidebar_status()
settings = get_settings()
st.title("🥇 Golden dataset")
st.caption(
    "The set of questions with known right answers that every change must pass. It is versioned like code, "
    "lives in data/golden.jsonl (and as the Langfuse dataset citesure-golden), and grows from real failures."
)

st.subheader("How a case is born")
st.graphviz_chart(
    """
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#fff4e6", fontname="Helvetica", fontsize=11];
  ea [label="1. Error analysis\\nread 30 traces,\\nname failure modes"];
  dims [label="2. Dimensions\\ntype · location ·\\nhops · phrasing"];
  hand [label="3a. Hand-written\\n20 cases"];
  synth [label="3b. Synthetic\\ntuples -> chunk ->\\nquestion (40)"];
  qc [label="4. Quality checks\\nevidence, leakage,\\nduplicates, balance"];
  rev [label="5. Human review\\nreviewed_by / _on"];
  ver [label="6. Version + split\\nsmoke · dev ·\\nholdout · adversarial"];
  use [label="7. Used by CI gate,\\nexperiments, judge\\ncalibration", fillcolor="#e7f5ff"];
  prod [label="8. Production failures\\n(review queue,\\nthumbs-down, judges)", fillcolor="#ffe3e3"];
  ea -> dims -> hand -> qc; dims -> synth -> qc; qc -> rev -> ver -> use -> prod;
  prod -> qc [label=" candidates", color="#c92a2a", fontcolor="#c92a2a", penwidth=2];
}
""",
    width="stretch",
)

cases, issues = validate()
saved = []
eval_dir = settings.runs_dir / "evals"
if eval_dir.exists():
    latest: dict[str, dict] = {}
    for p in sorted(eval_dir.glob("*_all.json")):
        rep = json.loads(p.read_text())
        latest[rep["summary"]["version"]] = rep
    saved = list(latest.values())
h = health(cases, saved or None)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Dataset version", dataset_version())
c2.metric("Cases", h["cases"])
c3.metric("Unanswerable share", f"{h['unanswerable_share']:.0%}", help="Aim for about 15%: these test abstention.")
c4.metric("From production", f"{h['share_production']:.0%}", help="Should grow over time; real failures beat imagined ones.")
c5.metric("Saturated cases", "–" if h["saturated_cases"] is None else h["saturated_cases"],
          help="Cases every saved version passes on the full set. They stop telling you anything; write harder ones.")

tab_cases, tab_slices, tab_quality, tab_cand, tab_use = st.tabs(
    ["Cases", "Slices and splits", "Quality checks", "Candidates waiting", "How it is used"]
)

with tab_cases:
    df = pd.DataFrame([{
        "id": c.id, "split": c.split, "smoke": c.smoke, "type": c.tags.type, "location": c.tags.location,
        "hops": c.tags.hops, "phrasing": c.tags.phrasing, "source": c.source, "should_abstain": c.should_abstain,
        "question": c.question, "expected_answer": c.expected_answer, "gold_chunks": ", ".join(c.gold_chunk_ids),
        "expected_tools": ", ".join(c.expected_tools), "max_tool_calls": c.max_tool_calls,
        "added_in": c.added_in, "reviewed_by": c.reviewed_by,
    } for c in cases])
    f1, f2, f3 = st.columns(3)
    split = f1.multiselect("Split", sorted(df.split.unique()))
    qtype = f2.multiselect("Type", sorted(df.type.unique()))
    source = f3.multiselect("Source", sorted(df.source.unique()))
    view = df
    if split:
        view = view[view.split.isin(split)]
    if qtype:
        view = view[view.type.isin(qtype)]
    if source:
        view = view[view.source.isin(source)]
    st.dataframe(view, hide_index=True, width="stretch")
    with st.expander("Fields of one case (schema)"):
        st.json(cases[0].model_dump() if cases else {})

with tab_slices:
    counts = slice_counts(cases)
    st.dataframe(pd.DataFrame([{"dimension": d, "value": v, "cases": n, "enough (≥5)": "✅" if n >= 5 else "⚠️"}
                               for (d, v), n in counts.items()]), hide_index=True, width="stretch")
    st.markdown(
        "- **smoke**: a small subset flagged `smoke: true`, run on every pull request (fast, cheap).\n"
        "- **dev**: what you may look at while tuning prompts and retrieval.\n"
        "- **holdout**: never looked at while tuning; run only before a release to catch overfitting to the set.\n"
        "- **adversarial**: false premises, injected instructions, papers not in the library."
    )

with tab_quality:
    errors = [i for i in issues if i.severity == "error"]
    warns = [i for i in issues if i.severity == "warning"]
    if errors:
        st.error(f"{len(errors)} error(s): CI will block until they are fixed.")
    else:
        st.success("No blocking errors.")
    if warns:
        st.warning(f"{len(warns)} warning(s) to look at.")
    st.dataframe(pd.DataFrame([i.__dict__ for i in issues]) if issues else pd.DataFrame(), hide_index=True, width="stretch")
    st.markdown(
        "| Check | Rule |\n|---|---|\n"
        "| Schema | Every field present and well formed (pydantic `GoldenCase`) |\n"
        "| Answerable | The evidence quote exists verbatim in a gold chunk |\n"
        "| Truly unanswerable | No chunk covers most of the question (live: a judge over the top 20 chunks, then a human) |\n"
        "| No leakage | The question does not copy 6+ words in a row from its chunk |\n"
        "| No duplicates | No two questions are near-identical |\n"
        "| Balanced | Every reported slice has at least 5 cases |\n"
        "| Human reviewed | reviewed_by and reviewed_on are filled |"
    )

with tab_cand:
    cands = read_jsonl(CANDIDATES_PATH)
    if not cands:
        st.info("No candidates yet. Save one from **Trace a run**, or run `make export-failures`.")
    else:
        st.dataframe(pd.DataFrame(cands), hide_index=True, width="stretch")
        st.markdown("Promote reviewed candidates with `make promote`. It assigns ids, tags them `source: production`, "
                    "bumps the minor version, runs the quality checks and logs the change in data/CHANGELOG.md.")

with tab_use:
    st.dataframe(pd.DataFrame([
        {"use": "CI smoke gate", "cases": "smoke subset", "when": "every pull request", "decides": "merge or block"},
        {"use": "Full regression", "cases": "dev + adversarial", "when": "merge to main, nightly", "decides": "release or roll back"},
        {"use": "Experiments", "cases": "dev", "when": "each candidate change", "decides": "which variant ships"},
        {"use": "Holdout check", "cases": "holdout", "when": "before each release", "decides": "whether we tuned to the test"},
        {"use": "Slice scorecard", "cases": "all, by tag", "when": "every run", "decides": "which question types need work"},
        {"use": "Retrieval tuning", "cases": "cases with gold_chunk_ids", "when": "changing chunking, k, embeddings", "decides": "recall@k and MRR without paying for generation"},
        {"use": "Judge regression", "cases": "data/judge_labels.jsonl", "when": "judge prompt or model changes", "decides": "whether the judge is still trustworthy"},
    ]), hide_index=True, width="stretch")
    st.markdown("Versioning: adding cases is a minor bump (v1.0 → v1.1); changing a label or rubric is a major bump (v2.0) and needs a new baseline. Never edit a case silently.")
