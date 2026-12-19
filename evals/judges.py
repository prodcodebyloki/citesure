"""LLM judges, one per failure mode, always binary (PASS or FAIL).

* citation_support: is this sentence supported by the chunk it cites?
* abstention:       on an unanswerable question, did the answer say so
                    without inventing an answer?

Live mode calls the judge model (CITESURE_JUDGE_MODEL). Demo mode uses a
transparent word-overlap heuristic so the whole pipeline runs offline; its
verdicts are labelled "heuristic" everywhere so nobody mistakes them for a
calibrated judge. Calibrate the real judge with evals/calibrate_judge.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings, get_settings
from app.generator import is_abstention
from app.retriever import tokenize
from evals.checks import CITATION_RE, sentences

PROMPTS = Path(__file__).parent / "prompts"


@dataclass
class SentenceVerdict:
    sentence: str
    chunk_ids: list[str]
    verdict: str  # PASS | FAIL
    rationale: str


@dataclass
class JudgeResult:
    name: str
    passed: bool
    method: str  # "llm:<model>" or "heuristic"
    details: list[SentenceVerdict] = field(default_factory=list)
    reason: str = ""


def _llm(prompt: str, settings: Settings) -> str:
    from openai import OpenAI

    resp = OpenAI(api_key=settings.openai_api_key).chat.completions.create(
        model=settings.judge_model, messages=[{"role": "user", "content": prompt}], temperature=0
    )
    return (resp.choices[0].message.content or "").strip()


def _last_line_verdict(text: str) -> str:
    last = text.strip().splitlines()[-1].strip().upper() if text.strip() else ""
    return "PASS" if "PASS" in last and "FAIL" not in last else "FAIL"


def support_one(sentence: str, chunk_text: str, settings: Settings | None = None) -> tuple[str, str]:
    """Judge one (sentence, cited chunk) pair. Returns (verdict, rationale)."""
    settings = settings or get_settings()
    if settings.live:
        prompt = (PROMPTS / "citation_support.txt").read_text().format(sentence=sentence, chunk_text=chunk_text)
        out = _llm(prompt, settings)
        return _last_line_verdict(out), out
    claim = set(tokenize(CITATION_RE.sub("", sentence)))
    source = set(tokenize(chunk_text))
    if not claim:
        return "PASS", "heuristic: nothing to check"
    covered = len(claim & source) / len(claim)
    verdict = "PASS" if covered >= 0.8 else "FAIL"
    return verdict, f"heuristic: {covered:.0%} of the sentence's words appear in the cited chunk"


def citation_support(answer: str, chunk_text: dict[str, str], abstained: bool, settings: Settings | None = None) -> JudgeResult:
    settings = settings or get_settings()
    method = f"llm:{settings.judge_model}" if settings.live else "heuristic"
    if abstained:
        return JudgeResult("citation_support", True, method, reason="abstention, nothing to support")
    details = []
    for s in sentences(answer):
        ids = CITATION_RE.findall(s)
        if not ids:
            details.append(SentenceVerdict(s, [], "FAIL", "no citation"))
            continue
        verdicts = [support_one(s, chunk_text.get(i, ""), settings) for i in ids]
        ok = any(v == "PASS" for v, _ in verdicts)
        details.append(SentenceVerdict(s, ids, "PASS" if ok else "FAIL", verdicts[0][1]))
    failed = [d for d in details if d.verdict == "FAIL"]
    reason = f"{len(failed)} of {len(details)} sentences unsupported" if failed else "every sentence supported"
    return JudgeResult("citation_support", not failed, method, details, reason)


def abstention(question: str, answer: str, should_abstain: bool, settings: Settings | None = None) -> JudgeResult:
    settings = settings or get_settings()
    abstained = is_abstention(answer)
    if not should_abstain:
        ok = not abstained
        return JudgeResult("abstention", ok, "code", reason="answered" if ok else "refused an answerable question")
    if settings.live:
        prompt = (PROMPTS / "abstention.txt").read_text().format(question=question, answer=answer)
        out = _llm(prompt, settings)
        v = _last_line_verdict(out)
        return JudgeResult("abstention", v == "PASS", f"llm:{settings.judge_model}", reason=out)
    return JudgeResult(
        "abstention", abstained, "heuristic", reason="said the papers don't say" if abstained else "answered anyway"
    )
