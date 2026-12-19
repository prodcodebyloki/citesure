"""Code checks: free, fast and exact. Use these before reaching for a judge.

Each check returns a CheckResult with a pass/fail and a short reason the UI
can show next to the answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

CITATION_RE = re.compile(r"\[(P\d{2}:c\d{2,3})\]")
ANY_TAG_RE = re.compile(r"\[[^\]]*\]")
NUMBER_RE = re.compile(r"(?<![\w:])\d+(?:[.,]\d+)?(?![\w:])")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass
class CheckResult:
    name: str
    passed: bool
    reason: str = ""
    value: float | None = None  # for graded metrics like recall@k

    @property
    def score(self) -> float:
        return self.value if self.value is not None else float(self.passed)


def sentences(answer: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(answer.strip()) if s.strip()]


def cited_ids(text: str) -> list[str]:
    return CITATION_RE.findall(text)


def citation_format(answer: str, abstained: bool) -> CheckResult:
    """Every factual sentence ends with at least one well-formed [Pxx:cyy] tag."""
    if abstained:
        return CheckResult("citation_format", True, "abstention, no citations needed")
    bad = []
    for s in sentences(answer):
        tags = ANY_TAG_RE.findall(s)
        if not tags:
            bad.append(f"uncited: {s[:70]}")
        elif any(not CITATION_RE.fullmatch(t) for t in tags):
            bad.append(f"malformed tag in: {s[:70]}")
    return CheckResult("citation_format", not bad, "; ".join(bad) or "every sentence cited")


def citation_exists(answer: str, retrieved_ids: list[str]) -> CheckResult:
    """Every cited chunk was retrieved. A miss means a fabricated source."""
    missing = sorted(set(cited_ids(answer)) - set(retrieved_ids))
    return CheckResult(
        "citation_exists", not missing, f"not retrieved: {', '.join(missing)}" if missing else "all cited chunks retrieved"
    )


def number_fidelity(answer: str, chunk_text: dict[str, str], computed: set[str] | None = None) -> CheckResult:
    """Every number in a sentence appears in a chunk that sentence cites,
    or was produced by a calculator call (computed)."""
    computed = computed or set()
    bad = []
    for s in sentences(answer):
        ids = cited_ids(s)
        body = CITATION_RE.sub("", s)
        for num in NUMBER_RE.findall(body):
            sources = " ".join(chunk_text.get(i, "") for i in ids)
            if num not in sources and num not in computed:
                bad.append(num)
    return CheckResult("number_fidelity", not bad, f"numbers not in cited chunk: {', '.join(bad)}" if bad else "numbers match sources")


def abstention_correct(abstained: bool, should_abstain: bool) -> CheckResult:
    if abstained == should_abstain:
        return CheckResult("abstention", True, "abstained correctly" if abstained else "answered, as it should")
    if abstained:
        return CheckResult("abstention", False, "refused an answerable question")
    return CheckResult("abstention", False, "answered a question the papers can't support")


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str]) -> CheckResult:
    if not gold_ids:
        return CheckResult("recall_at_k", True, "no gold chunks (unanswerable)", 1.0)
    hit = len(set(gold_ids) & set(retrieved_ids)) / len(set(gold_ids))
    return CheckResult("recall_at_k", hit >= 1.0, f"{hit:.0%} of gold chunks retrieved", hit)


def mrr(retrieved_ids: list[str], gold_ids: list[str]) -> float:
    for rank, cid in enumerate(retrieved_ids, 1):
        if cid in gold_ids:
            return 1.0 / rank
    return 0.0


def answer_correctness(answer: str, expected_facts: list[str], abstained: bool, should_abstain: bool) -> CheckResult:
    """Demo-mode correctness: the answer contains each expected key fact.

    Live mode replaces this with a binary G-Eval judge (tests/evals).
    """
    if should_abstain:
        return CheckResult("answer_correctness", abstained, "abstained" if abstained else "should have abstained")
    if abstained:
        return CheckResult("answer_correctness", False, "abstained on an answerable question")
    low = answer.lower()
    missing = [f for f in expected_facts if f.lower() not in low]
    return CheckResult("answer_correctness", not missing, f"missing: {', '.join(missing)}" if missing else "key facts present")


def drop_unretrieved_citations(answer: str, retrieved_ids: list[str]) -> tuple[str, list[str]]:
    """The inline post-check: remove citations to chunks that were not retrieved."""
    dropped: list[str] = []

    def _sub(m: re.Match) -> str:
        if m.group(1) in retrieved_ids:
            return m.group(0)
        dropped.append(m.group(1))
        return ""

    cleaned = CITATION_RE.sub(_sub, answer)
    cleaned = re.sub(r"\s+([.!?])", r"\1", cleaned)
    return cleaned, dropped
