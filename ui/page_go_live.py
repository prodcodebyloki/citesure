"""Go live and monitor: the path from a fix to production, and the live dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import events
from app.config import ROOT, get_settings
from evals.golden_quality import validate
from ui.common import sidebar_status

sidebar_status()
s = get_settings()
st.title("🚀 Go live and monitor")

st.subheader("How a change reaches users")
st.graphviz_chart(
    """
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f4f6fb", fontname="Helvetica", fontsize=11];
  fix [label="Fix on a branch\\n(prompt, chunking, k)"];
  local [label="make eval\\n(local, smoke + dev)"];
  pr [label="Pull request"];
  smoke [label="CI: smoke split\\n+ unit tests\\n+ golden validation", fillcolor="#fff4e6"];
  merge [label="Merge to main"];
  full [label="CI: full regression\\n(dev + adversarial)\\n+ nightly", fillcolor="#fff4e6"];
  deploy [label="Streamlit Cloud\\nredeploys main", fillcolor="#e7f5ff"];
  watch [label="Dashboard by\\napp_version", fillcolor="#ebfbee"];
  rollback [label="Roll back:\\nrevert the commit", fillcolor="#ffe3e3"];
  fix -> local -> pr -> smoke -> merge -> full -> deploy -> watch;
  smoke -> fix [label=" red: blocked", color="#c92a2a", fontcolor="#c92a2a"];
  watch -> rollback [label=" drop after deploy", color="#c92a2a", fontcolor="#c92a2a"];
}
""",
    width="stretch",
)

st.subheader("Readiness")
_, issues = validate()
checks = [
    ("Golden set has no blocking errors", not [i for i in issues if i.severity == "error"], "make validate"),
    ("OpenAI key set (live answers and judges)", bool(s.openai_api_key), "add OPENAI_API_KEY to .env or Streamlit secrets"),
    ("Langfuse keys set (traces, scores, online judges)", s.langfuse_enabled, "add LANGFUSE_PUBLIC_KEY / SECRET_KEY / HOST"),
    ("Real papers ingested into Qdrant", s.qdrant_path.exists(), "make ingest (after adding PDFs to data/papers/)"),
    ("CI workflow present", (ROOT / ".github/workflows/evals.yml").exists(), ".github/workflows/evals.yml"),
    ("App version set for this deploy", bool(s.app_version), "CITESURE_APP_VERSION"),
]
st.dataframe(pd.DataFrame([{"ready": "✅" if ok else "⬜", "item": name, "how": how} for name, ok, how in checks]),
             hide_index=True, width="stretch")
st.caption("Demo mode is fine for showing the system; every ⬜ is a step on the build checklist in README.md.")

st.subheader("Live dashboard")
all_events = events.read_events()
done = [e for e in all_events if e["type"] == "run.completed"]
if not done:
    st.info("No traffic yet. Ask a few questions, or run `make simulate` to send about 100 simulated questions.")
    st.stop()

fb = {e["run_id"]: e["payload"]["value"] for e in all_events if e["type"] == "feedback.received"}
rows = []
for e in done:
    p = e["payload"]
    row = {"version": p.get("version"), "latency_ms": p.get("latency_ms", 0), "cost_usd": p.get("cost_usd", 0.0),
           "abstained": p.get("abstained"), "feedback": fb.get(e["run_id"]), "day": e["ts"][:10]}
    for k, v in (p.get("scores") or {}).items():
        row[k] = v
    rows.append(row)
df = pd.DataFrame(rows)
guard_cols = [c for c in ("citation_format", "citation_exists", "number_fidelity", "tool_args", "tool_success",
                          "tool_result_used", "tool_efficiency") if c in df]

agg = df.groupby("version").agg(
    answers=("latency_ms", "size"),
    p95_latency_ms=("latency_ms", lambda x: round(x.quantile(0.95), 1)),
    cost_per_answer=("cost_usd", "mean"),
    abstain_rate=("abstained", "mean"),
    feedback_given=("feedback", lambda x: x.notna().sum()),
    thumbs_down=("feedback", lambda x: int((x == 0).sum())),
)
for c in guard_cols:
    agg[f"{c} pass"] = df.groupby("version")[c].mean()
fmt = agg.copy()
for c in [c for c in fmt.columns if c.endswith("pass") or c == "abstain_rate"]:
    fmt[c] = fmt[c].map(lambda x: f"{x:.0%}")
fmt["cost_per_answer"] = fmt["cost_per_answer"].map(lambda x: f"${x:.4f}")
st.dataframe(fmt, width="stretch")

if guard_cols:
    st.markdown("**Guardrail pass rate by day and version**")
    daily = df.groupby(["day", "version"])[guard_cols].mean().reset_index()
    daily["all guardrails"] = daily[guard_cols].mean(axis=1)
    st.line_chart(daily.pivot(index="day", columns="version", values="all guardrails"))

tool_events = [e for e in all_events if e["type"] in ("tool.called", "tool.failed")]
if tool_events:
    st.markdown("**Tool calls**")
    tdf = pd.DataFrame([{"tool": e["payload"]["tool"], "ok": e["type"] == "tool.called",
                         "ms": e["payload"].get("duration_ms", 0)} for e in tool_events])
    st.dataframe(tdf.groupby("tool").agg(calls=("ok", "size"), success_rate=("ok", "mean"),
                                         p95_ms=("ms", lambda x: round(x.quantile(0.95), 2))),
                 width="stretch")

counts = pd.Series([e["type"] for e in all_events]).value_counts().rename_axis("event").reset_index(name="count")
st.markdown("**Events recorded**")
st.dataframe(counts, hide_index=True)

st.subheader("Weekly review")
st.markdown(
    "1. Fill a review queue with about 30 runs: guardrail failures, thumbs-downs, low online-judge scores, and a few random ones "
    "(random catches failures no signal describes). On **Trace a run**, filter by each.\n"
    "2. Label each one; compare your labels with the judge's to catch judge drift.\n"
    "3. Save confirmed failures as candidates, then `make promote` and re-run CI. The next PR is gated on them."
)
