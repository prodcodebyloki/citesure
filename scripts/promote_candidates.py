"""Promote reviewed candidates into the golden dataset.

    python -m scripts.promote_candidates                    # production candidates (data/candidates.jsonl)
    python -m scripts.promote_candidates --drafts           # reviewed synthetic drafts (data/synthetic_drafts.jsonl)

A candidate is promoted only if it has a question, reviewed_by and reviewed_on.
Promotion assigns the next ids, bumps the dataset minor version (v1.0 -> v1.1),
puts new cases in the dev split, runs the quality checks (rolling back on
errors), logs the change in data/CHANGELOG.md and emits golden.case_added.
"""

from __future__ import annotations

import argparse
import json
from datetime import date

from app import events
from app.config import ROOT, get_settings
from evals.golden_quality import validate
from evals.runner import dataset_version

CANDIDATES = ROOT / "data" / "candidates.jsonl"
DRAFTS = ROOT / "data" / "synthetic_drafts.jsonl"
CHANGELOG = ROOT / "data" / "CHANGELOG.md"


def _read(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def _default_tags(c: dict) -> dict:
    if c.get("tags"):
        return c["tags"]
    if c.get("should_abstain"):
        return {"type": "unanswerable", "location": "none", "hops": 0, "phrasing": "vague"}
    hops = 3 if len({g.split(":")[0] for g in c.get("gold_chunk_ids", [])}) > 1 else 1
    return {"type": "factual_lookup", "location": "results", "hops": hops, "phrasing": "vague"}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--drafts", action="store_true")
    args = p.parse_args()
    src = DRAFTS if args.drafts else CANDIDATES
    rows = _read(src)
    ready = [r for r in rows if r.get("question") and r.get("reviewed_by") and r.get("reviewed_on")
             and not r["question"].startswith("[DRAFT")]
    waiting = [r for r in rows if r not in ready]
    if not ready:
        print(f"Nothing reviewed in {src.name} yet ({len(rows)} waiting).")
        return 0

    golden_path = get_settings().golden_path
    before = golden_path.read_text()
    existing = [json.loads(x) for x in before.splitlines() if x.strip()]
    next_num = max(int(c["id"][2:]) for c in existing) + 1
    major, minor = dataset_version()[1:].split(".")
    new_version = f"v{major}.{int(minor) + 1}"

    added = []
    for r in ready:
        case = {
            "id": f"g-{next_num:03d}", "question": r["question"], "turns": r.get("turns"),
            "expected_answer": r.get("expected_answer", ""), "expected_facts": r.get("expected_facts", []),
            "gold_paper_ids": sorted({g.split(":")[0] for g in r.get("gold_chunk_ids", [])}),
            "gold_chunk_ids": r.get("gold_chunk_ids", []), "evidence_quote": r.get("evidence_quote", ""),
            "should_abstain": bool(r.get("should_abstain")),
            "expected_behaviour": r.get("expected_behaviour") or ("abstain" if r.get("should_abstain") else "answer"),
            "tags": _default_tags(r), "split": "dev", "smoke": False,
            "source": r.get("source", "production"), "added_in": new_version,
            "reviewed_by": r["reviewed_by"], "reviewed_on": r["reviewed_on"],
            "notes": f"failure mode: {r.get('failure_mode', 'n/a')}; from run {r.get('from_run_id', 'n/a')}".strip(),
        }
        added.append(case)
        next_num += 1

    with golden_path.open("a", encoding="utf-8") as fh:
        for c in added:
            fh.write(json.dumps(c) + "\n")
    _, issues = validate()
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        golden_path.write_text(before)
        print("Rolled back: the new cases fail quality checks:")
        for i in errors:
            print(f"  {i.case_id} {i.check}: {i.message}")
        return 1

    src.write_text("".join(json.dumps(r) + "\n" for r in waiting))
    with CHANGELOG.open("a", encoding="utf-8") as fh:
        fh.write(f"\n## {new_version} ({date.today().isoformat()})\n")
        for c in added:
            fh.write(f"- Added {c['id']} ({c['source']}, {c['tags']['type']}): {c['question'][:90]}\n")
    for c in added:
        events.emit("golden.case_added", case_id=c["id"], source=c["source"], dataset_version=new_version)
    print(f"Added {len(added)} case(s) as {new_version}. Check their tags, commit, and open a PR so CI is gated on them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
