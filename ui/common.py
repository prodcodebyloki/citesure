"""Shared helpers for the Streamlit pages."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from app.config import CHECK_DESCRIPTIONS, LAUNCH_BARS, ROOT, get_settings
from app.retriever import chunk_by_id

CANDIDATES_PATH = ROOT / "data" / "candidates.jsonl"

STATUS_ICON = {"ok": "✅", "warning": "⚠️", "error": "❌"}


def sidebar_status() -> None:
    s = get_settings()
    with st.sidebar:
        st.markdown("### System status")
        st.markdown(f"**Mode:** `{s.mode}`" + (" (no API keys, stubs on)" if s.mode == "demo" else ""))
        st.markdown(f"**App version:** `{s.app_version}`  ·  **Env:** `{s.environment}`")
        st.markdown(
            "**Tracing:** "
            + (f"Langfuse at {s.langfuse_host}" if s.langfuse_enabled else "local event log only")
        )
        st.markdown(f"**Retrieval:** {'Qdrant + embeddings' if s.live and s.qdrant_path.exists() else 'BM25 over ' + s.corpus_path.name}")
        if s.mode == "demo":
            st.caption(
                "Demo mode runs fully offline with a deterministic stub generator and heuristic judges. "
                "Add OPENAI_API_KEY (and Langfuse keys) to .env to go live."
            )


def check_badges(scores: dict[str, float]) -> str:
    parts = []
    for name, value in scores.items():
        ok = value >= LAUNCH_BARS.get(name, 1.0)
        parts.append(f"{'🟢' if ok else '🔴'} `{name}`")
    return "  ".join(parts)


def show_steps(steps: list[dict]) -> None:
    """The 'what the agent did' timeline."""
    for i, step in enumerate(steps, 1):
        icon = STATUS_ICON.get(step.get("status", "ok"), "•")
        with st.expander(f"{icon} Step {i}: **{step['name']}** · {step['duration_ms']} ms · {step['summary']}"):
            c1, c2 = st.columns(2)
            c1.markdown("**Input**")
            c1.json(step.get("inputs", {}), expanded=False)
            c2.markdown("**Output**")
            c2.json(step.get("outputs", {}), expanded=False)


def show_tool_calls(calls: list[dict], scores: dict[str, float] | None = None) -> None:
    """Table of every tool call the agent made, with its tool-eval badges."""
    import pandas as pd

    if not calls:
        st.caption("No tools were called.")
        return
    st.dataframe(pd.DataFrame([{
        "#": i, "tool": c["name"], "arguments": ", ".join(f"{k}={v!r}" for k, v in c["args"].items()),
        "ok": "✅" if c["ok"] else "❌", "result": c.get("result_summary") or c.get("error") or "",
        "why": c.get("reason", ""), "ms": c.get("duration_ms"),
    } for i, c in enumerate(calls, 1)]), hide_index=True, width="stretch")
    if scores:
        tool_scores = {k: v for k, v in scores.items() if k.startswith("tool_")}
        if tool_scores:
            st.markdown("Tool checks: " + check_badges(tool_scores))


def show_citations(answer: str, retrieved: list[dict]) -> None:
    from evals.checks import cited_ids

    ids = list(dict.fromkeys(cited_ids(answer)))
    if not ids:
        return
    st.markdown("**Sources cited**")
    by_id = {c["chunk_id"]: c for c in retrieved}
    for cid in ids:
        c = by_id.get(cid) or (chunk_by_id(cid).model_dump() if chunk_by_id(cid) else None)
        if not c:
            st.warning(f"[{cid}] was cited but is not in the library")
            continue
        with st.expander(f"[{cid}] {c['paper_title']} · {c['section']}"):
            st.write(c["text"])


def trace_link(trace_url: str | None, run_id: str) -> None:
    if trace_url:
        st.markdown(f"🔎 [Open this run in Langfuse]({trace_url}) · local run id `{run_id}`")
    else:
        st.markdown(f"🔎 Trace it on the **Trace a run** page with run id `{run_id}`")


def check_help_table() -> list[dict]:
    return [
        {"check": k, "what it protects": CHECK_DESCRIPTIONS[k], "launch bar": f"{v:.0%}"}
        for k, v in LAUNCH_BARS.items()
    ]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
