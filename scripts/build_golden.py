"""Generate synthetic golden-case drafts in two steps (dimension tuples first).

    python -m scripts.build_golden --n 40                # writes data/synthetic_drafts.jsonl

Step 1 makes combinations of dimensions (type x location x hops x phrasing).
Step 2 picks a chunk that fits each combination and asks a model to write ONE
question only that chunk answers, without copying long phrases. In demo mode
step 2 uses a template instead of a model, so you can see the shape of the
output offline.

Drafts are NOT golden cases yet: review every one by hand (fix or delete),
fill reviewed_by and reviewed_on, then `make promote-drafts`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random

from app.config import ROOT, get_settings
from app.retriever import corpus

TYPES = ["factual_lookup", "number_from_table", "method_explanation", "cross_paper_comparison", "limitation", "unanswerable"]
LOCATIONS = ["abstract", "methods", "results", "discussion"]
HOPS = [1, 2, 3]
PHRASING = ["expert", "student", "vague"]
TYPE_LOCATION = {  # which locations make sense for which question type
    "number_from_table": ["results"],
    "method_explanation": ["methods"],
    "limitation": ["discussion"],
    "cross_paper_comparison": ["results", "methods"],
    "factual_lookup": LOCATIONS,
    "unanswerable": ["none"],
}
OUT = ROOT / "data" / "synthetic_drafts.jsonl"
PROMPT = (ROOT / "scripts" / "prompts" / "synthetic_question.txt")


def step1_tuples(n: int, seed: int = 13, unanswerable_share: float = 0.15) -> list[dict]:
    rng = random.Random(seed)
    combos = []
    for t in TYPES:
        for loc in TYPE_LOCATION[t]:
            hops = [0] if t == "unanswerable" else ([3] if t == "cross_paper_comparison" else [1, 2])
            for h, ph in itertools.product(hops, PHRASING):
                combos.append({"type": t, "location": loc, "hops": h, "phrasing": ph})
    unans = [c for c in combos if c["type"] == "unanswerable"]
    rest = [c for c in combos if c["type"] != "unanswerable"]
    k_un = round(n * unanswerable_share)
    picked = rng.choices(unans, k=k_un) + rng.choices(rest, k=n - k_un)
    rng.shuffle(picked)
    return picked


def step2_question(tup: dict, rng: random.Random) -> dict:
    chunks = corpus()
    settings = get_settings()
    if tup["type"] == "cross_paper_comparison":
        a, b = rng.sample([c for c in chunks if c.section == tup["location"]], 2)
        sources = [a, b]
    elif tup["type"] == "unanswerable":
        sources = [rng.choice(chunks)]
    else:
        pool = [c for c in chunks if c.section == tup["location"]] or list(chunks)
        sources = [rng.choice(pool)]
    if settings.live:
        from openai import OpenAI

        prompt = PROMPT.read_text().format(
            chunks="\n\n".join(f"[{c.chunk_id}] ({c.paper_title}) {c.text}" for c in sources),
            phrasing=tup["phrasing"], type=tup["type"],
        )
        resp = OpenAI(api_key=settings.openai_api_key).chat.completions.create(
            model=settings.app_model, messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}, temperature=0.7,
        )
        draft = json.loads(resp.choices[0].message.content)
    else:
        c = sources[0]
        draft = {
            "question": f"[DRAFT, write me] A {tup['phrasing']} {tup['type'].replace('_', ' ')} question about {c.paper_title}",
            "expected_answer": "", "evidence_quote": "" if tup["type"] == "unanswerable" else c.text.split(". ")[0],
        }
    unans = tup["type"] == "unanswerable"
    return {
        "question": draft.get("question", ""),
        "expected_answer": "The papers in the library don't say." if unans else draft.get("expected_answer", ""),
        "expected_facts": [],
        "gold_paper_ids": [] if unans else sorted({c.paper_id for c in sources}),
        "gold_chunk_ids": [] if unans else [c.chunk_id for c in sources],
        "evidence_quote": "" if unans else draft.get("evidence_quote", ""),
        "should_abstain": unans,
        "expected_behaviour": "abstain" if unans else "answer",
        "tags": {"type": tup["type"], "location": "none" if unans else tup["location"], "hops": 0 if unans else tup["hops"],
                 "phrasing": tup["phrasing"]},
        "source": "synthetic",
        "reviewed_by": "", "reviewed_on": "",
        "notes": f"generated from {[c.chunk_id for c in sources]}; review before promoting",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()
    rng = random.Random(args.seed)
    tuples = step1_tuples(args.n, args.seed)
    with OUT.open("w", encoding="utf-8") as fh:
        for t in tuples:
            fh.write(json.dumps(step2_question(t, rng)) + "\n")
    print(f"wrote {len(tuples)} drafts to {OUT.relative_to(ROOT)}. Review each one before promoting.")


if __name__ == "__main__":
    main()
