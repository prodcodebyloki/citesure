"""Evals and the gate: run the golden set, read the scorecard, compare versions."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.config import MIN_SLICE_PASS_RATE, get_settings
from app.generator import VERSIONS
from evals.runner import SPLITS, run_eval
from ui.common import sidebar_status

sidebar_status()
settings = get_settings()
st.title("🧪 Evals and the gate")
st.caption(
    "This is what CI runs on every pull request. A change ships only if every launch bar is met, no slice falls "
    f"below {MIN_SLICE_PASS_RATE:.0%}, and no answer cites a chunk that was never retrieved."
)
if settings.live:
    st.warning("Live mode: running evals calls the app model and the judge model for every case, which costs money.")

c1, c2, c3 = st.columns(3)
split = c1.selectbox("Split", SPLITS, index=SPLITS.index("smoke"))
version = c2.selectbox("Version", list(VERSIONS), index=1, format_func=lambda v: VERSIONS[v]["label"])
compare = c3.selectbox("Compare with", ["none"] + [v for v in VERSIONS], index=1,
                       format_func=lambda v: "none" if v == "none" else VERSIONS[v]["label"])

if st.button("Run evals", type="primary"):
    with st.spinner(f"Running {version} on the {split} split…"):
        rep = run_eval(split, version)
        rep.save()
        st.session_state.eval_main = rep
        st.session_state.eval_other = None
        if compare != "none" and compare != version:
            other = run_eval(split, compare)
            other.save()
            st.session_state.eval_other = other

rep = st.session_state.get("eval_main")
other = st.session_state.get("eval_other")
if rep is None:
    st.info("Pick a split and press **Run evals**. Try v2 on smoke (passes), then v1 (blocked).")
else:
    s = rep.summary()
    if s["gate_passed"]:
        st.success(f"GATE PASSED · {VERSIONS[rep.version]['label']} on {rep.split} ({rep.n} cases)")
    else:
        st.error(f"GATE FAILED · {VERSIONS[rep.version]['label']} on {rep.split} ({rep.n} cases)")
        for r in s["gate_reasons"]:
            st.markdown(f"- {r}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pass all checks", f"{s['pass_all']:.0%}",
              delta=None if not other else f"{(s['pass_all'] - other.pass_rate()) * 100:+.0f} pts vs {other.version}")
    m2.metric("95% interval", f"{s['ci95'][0]:.0%} to {s['ci95'][1]:.0%}", help="Bootstrap. With few cases, a 5-point swing can be noise.")
    m3.metric("Retrieval failures", s["attribution"]["retrieval"], help="Gold chunk never reached the model: fix chunking, k or embeddings.")
    m4.metric("Generation failures", s["attribution"]["generation"], help="Evidence was there, answer misused it: fix the prompt or model.")

    table = pd.DataFrame(s["checks"])
    table["pass_rate"] = table["pass_rate"].map(lambda x: f"{x:.0%}")
    table["bar"] = table["bar"].map(lambda x: f"{x:.0%}")
    table["meets_bar"] = table["meets_bar"].map(lambda x: "✅" if x else "❌")
    if other:
        o = {r["check"]: r["pass_rate"] for r in other.check_table()}
        table[f"{other.version}"] = [f"{o[c]:.0%}" for c in table["check"]]
    st.markdown("**Scorecard** (each bar maps to a user harm)")
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("**Slice scorecard** (averages hide weak question types)")
    sl = pd.DataFrame(rep.slices())
    sl["flag"] = sl.apply(lambda r: "⚠️" if r["cases"] >= 3 and r["pass_rate"] < MIN_SLICE_PASS_RATE else "", axis=1)
    sl["pass_rate"] = sl["pass_rate"].map(lambda x: f"{x:.0%}")
    st.dataframe(sl, hide_index=True, width="stretch")

    st.markdown("**Every case**")
    cases = pd.DataFrame([{
        "case": r.case_id, "passed": "✅" if r.passed else "❌", "cause": r.attribution or "",
        "failed checks": "; ".join(f"{k}: {v}" for k, v in r.reasons.items()), "question": r.question,
        "answer": r.answer, "judge": r.judge_method,
    } for r in rep.results])
    st.dataframe(cases, hide_index=True, width="stretch")
    st.caption("Eval runs are not written to the chat log. Re-ask a failing question on **Ask CiteSure** to trace it step by step.")

st.divider()
st.subheader("History")
eval_dir = settings.runs_dir / "evals"
files = sorted(eval_dir.glob("*.json"), reverse=True) if eval_dir.exists() else []
if files:
    hist = []
    for p in files[:50]:
        sm = json.loads(p.read_text())["summary"]
        hist.append({"when": sm["created_at"], "version": sm["version"], "split": sm["split"], "cases": sm["cases"],
                     "pass_all": f"{sm['pass_all']:.0%}", "gate": "pass" if sm["gate_passed"] else "FAIL",
                     "dataset": sm["dataset_version"], "mode": sm["mode"]})
    st.dataframe(pd.DataFrame(hist), hide_index=True, width="stretch")
else:
    st.caption("No saved runs yet. Each run is saved to runs/evals/ with the dataset version and app version.")
