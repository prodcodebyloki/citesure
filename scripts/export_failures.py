"""Turn flagged production runs into golden-case candidates.

    python -m scripts.export_failures              # from the local event log
    python -m scripts.export_failures --langfuse   # from Langfuse traces with low scores

A run is flagged by a guardrail failure or a thumbs-down. Candidates go to
data/candidates.jsonl with empty expected answers: a person must confirm the
failure, write the expected answer and gold chunks, and sign it before
`make promote`.
"""

from __future__ import annotations

import argparse
import json

from app import events
from app.config import ROOT, get_settings

OUT = ROOT / "data" / "candidates.jsonl"


def from_events() -> list[dict]:
    evs = events.read_events()
    down = {e["run_id"] for e in evs if e["type"] == "feedback.received" and e["payload"].get("value") == 0}
    guard = {e["run_id"] for e in evs if e["type"] == "guardrail.failed"}
    flagged = down | guard
    seen_q, out = set(), []
    for e in evs:
        if e["type"] == "run.completed" and e["run_id"] in flagged:
            q = e["payload"]["question"]
            if q in seen_q:
                continue
            seen_q.add(q)
            out.append({
                "from_run_id": e["run_id"], "trace_url": e["payload"].get("trace_url"), "question": q,
                "bad_answer": e["payload"]["answer"], "expected_answer": "", "expected_facts": [],
                "gold_chunk_ids": [], "failure_mode": "thumbs-down" if e["run_id"] in down else "guardrail failed",
                "reviewed_by": "", "reviewed_on": "", "source": "production",
            })
    return out


def from_langfuse(limit: int = 50) -> list[dict]:
    """Thumbs-down scores in Langfuse -> candidates (written for the SDK v3+ public API)."""
    from langfuse import get_client

    client = get_client()
    out = []
    scores = client.api.scores.get_many(name="user_feedback", value_max=0, limit=limit)
    for sc in getattr(scores, "data", []):
        obs = client.api.observations.get_many(trace_id=sc.trace_id, is_root_observation=True, parse_io_as_json=True)
        root = obs.data[0] if getattr(obs, "data", None) else None
        inp = (getattr(root, "input", None) or {}) if root else {}
        outp = (getattr(root, "output", None) or {}) if root else {}
        out.append({
            "from_trace_id": sc.trace_id, "trace_url": client.get_trace_url(trace_id=sc.trace_id),
            "question": inp.get("question", "") if isinstance(inp, dict) else str(inp),
            "bad_answer": outp.get("answer", "") if isinstance(outp, dict) else str(outp),
            "expected_answer": "", "expected_facts": [], "gold_chunk_ids": [], "failure_mode": "thumbs-down",
            "reviewed_by": "", "reviewed_on": "", "source": "production",
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--langfuse", action="store_true")
    args = p.parse_args()
    if args.langfuse and not get_settings().langfuse_enabled:
        raise SystemExit("Langfuse keys are not set.")
    rows = from_langfuse() if args.langfuse else from_events()
    existing = {json.loads(x)["question"] for x in OUT.read_text().splitlines() if x.strip()} if OUT.exists() else set()
    new = [r for r in rows if r["question"] not in existing]
    with OUT.open("a", encoding="utf-8") as fh:
        for r in new:
            fh.write(json.dumps(r) + "\n")
    print(f"{len(new)} new candidate(s) in {OUT.relative_to(ROOT)}. Review them on the Golden dataset page.")


if __name__ == "__main__":
    main()
