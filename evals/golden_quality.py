"""Quality checks a case must pass before it enters the golden dataset.

    python -m scripts.validate_golden          # all checks, exit 1 on errors

Errors block a commit (CI runs this too). Warnings are things to look at.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from app.config import get_settings
from app.retriever import chunk_by_id, corpus, tokenize
from app.schema import GoldenCase

MIN_PER_SLICE = 5
DUPLICATE_JACCARD = 0.8
LEAK_NGRAM = 6  # a shared run of this many words means the question copied the chunk
UNANSWERABLE_MAX_OVERLAP = 0.6


@dataclass
class Issue:
    severity: str  # error | warning
    case_id: str
    check: str
    message: str


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def validate(path: Path | None = None) -> tuple[list[GoldenCase], list[Issue]]:
    path = path or get_settings().golden_path
    issues: list[Issue] = []
    cases: list[GoldenCase] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(GoldenCase(**json.loads(line)))
        except (ValidationError, json.JSONDecodeError) as exc:
            issues.append(Issue("error", f"line {n}", "schema", str(exc).splitlines()[0]))

    ids = Counter(c.id for c in cases)
    for cid, count in ids.items():
        if count > 1:
            issues.append(Issue("error", cid, "unique id", f"id used {count} times"))

    chunks = corpus()
    for c in cases:
        # Answerable: evidence quote exists verbatim in a gold chunk.
        if not c.should_abstain:
            if not c.gold_chunk_ids:
                issues.append(Issue("error", c.id, "answerable", "answerable case has no gold_chunk_ids"))
            missing = [g for g in c.gold_chunk_ids if chunk_by_id(g) is None]
            if missing:
                issues.append(Issue("error", c.id, "gold chunks exist", f"unknown chunk ids {missing}"))
            elif c.evidence_quote and not any(c.evidence_quote in chunk_by_id(g).text for g in c.gold_chunk_ids):
                issues.append(Issue("error", c.id, "evidence quote", "evidence_quote not found verbatim in any gold chunk"))
            # No leakage: the question should not copy a long run of the chunk's words.
            q = _words(c.question)
            for g in c.gold_chunk_ids:
                ch = chunk_by_id(g)
                if ch and _ngrams(q, LEAK_NGRAM) & _ngrams(_words(ch.text), LEAK_NGRAM):
                    issues.append(Issue("warning", c.id, "leakage", f"question copies {LEAK_NGRAM}+ words from {g}"))
        else:
            # Truly unanswerable: no chunk covers most of the question's words.
            qt = set(tokenize(c.question))
            best = max((len(qt & set(tokenize(ch.text))) / max(len(qt), 1) for ch in chunks), default=0)
            if best >= UNANSWERABLE_MAX_OVERLAP:
                issues.append(Issue("warning", c.id, "truly unanswerable",
                                    f"one chunk covers {best:.0%} of the question's words; check it really is unanswerable"))

    # No near-duplicates.
    toks = {c.id: set(tokenize(c.question)) for c in cases}
    keys = list(toks)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            inter, union = len(toks[a] & toks[b]), len(toks[a] | toks[b]) or 1
            if inter / union >= DUPLICATE_JACCARD:
                issues.append(Issue("error", f"{a}/{b}", "duplicates", f"questions {inter / union:.0%} similar"))

    # Balanced: every reported slice has enough cases.
    for (dim, val), n in slice_counts(cases).items():
        if n < MIN_PER_SLICE:
            issues.append(Issue("warning", "-", "balance", f"slice {dim}={val} has {n} case(s), fewer than {MIN_PER_SLICE}"))
    return cases, issues


def slice_counts(cases: list[GoldenCase]) -> dict[tuple[str, str], int]:
    counts: Counter = Counter()
    for c in cases:
        for dim, val in c.tags.model_dump().items():
            counts[(dim, str(val))] += 1
        counts[("source", c.source)] += 1
        counts[("split", c.split)] += 1
    return dict(sorted(counts.items()))


def health(cases: list[GoldenCase], saved_reports: list[dict] | None = None) -> dict:
    """Three numbers about the set itself."""
    n = len(cases) or 1
    prod = sum(c.source == "production" for c in cases) / n
    saturated = None
    if saved_reports:
        passing_sets = []
        for rep in saved_reports:
            passing_sets.append({r["case_id"] for r in rep["results"] if r["passed"]})
        saturated = len(set.intersection(*passing_sets)) if passing_sets else 0
    return {
        "cases": len(cases),
        "share_production": round(prod, 3),
        "unanswerable_share": round(sum(c.should_abstain for c in cases) / n, 3),
        "smallest_slice": min(slice_counts(cases).values(), default=0),
        "saturated_cases": saturated,
    }
