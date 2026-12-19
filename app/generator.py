"""Answer generation.

Two versions ship on purpose, so the evals have something to catch:

* v1 (naive):  top 3 chunks, "answer using the context", never abstains.
* v2 (fixed):  top 6 chunks, cite every claim, abstain when unsupported.

In demo mode the generator is a deterministic extractive stub that behaves
like each version, including v1's typical mistakes (answering unanswerable
questions, citing the wrong chunk, adding an uncited summary sentence). In
live mode it calls OpenAI with the prompt files in app/prompts/.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings, get_settings
from app.retriever import tokenize
from app.schema import RetrievedChunk, ToolCall

PROMPTS_DIR = Path(__file__).parent / "prompts"
ABSTAIN_TEXT = "The papers in the library don't say."
ABSTAIN_MARKERS = ("don't say", "do not say", "does not contain", "don't contain", "not in the library")

VERSIONS: dict[str, dict] = {
    "v1": {"top_k": 3, "prompt": "v1.txt", "abstains": False, "label": "v1 (naive)"},
    "v2": {"top_k": 6, "prompt": "v2.txt", "abstains": True, "label": "v2 (fixed)"},
}

# Rough USD prices per 1M tokens (input, output). Estimates for the dashboard;
# check the provider's pricing page before quoting them.
PRICES = {"gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00)}

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass
class Generation:
    text: str
    abstained: bool
    model: str
    prompt_name: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    notes: list[str] = field(default_factory=list)


def load_prompt(version: str) -> str:
    return (PROMPTS_DIR / VERSIONS[version]["prompt"]).read_text(encoding="utf-8")


def format_context(chunks: list[RetrievedChunk], tool_calls: list[ToolCall] | None = None) -> str:
    parts = [f"[{c.chunk_id}] ({c.paper_title}, {c.section})\n{c.text}" for c in chunks]
    for call in tool_calls or []:
        if call.ok and call.name == "calculator":
            parts.append(f"Calculator result: {call.result['expression']} = {call.result['result']}")
        if call.ok and call.name == "list_papers":
            parts.append("Library catalogue (cite a paper by its abstract chunk):\n" + "\n".join(
                f"[{p['abstract_chunk_id']}] {p['paper_id']}: {p['title']}" for p in call.result["papers"]))
    return "\n\n".join(parts)


def is_abstention(text: str) -> bool:
    low = text.lower().replace("’", "'")
    return any(m in low for m in ABSTAIN_MARKERS)


def generate(question: str, chunks: list[RetrievedChunk], version: str, tool_calls: list[ToolCall] | None = None,
             settings: Settings | None = None) -> Generation:
    settings = settings or get_settings()
    tool_calls = tool_calls or []
    if settings.live:
        return _openai_generate(question, chunks, version, tool_calls, settings)
    return _stub_generate(question, chunks, version, tool_calls)


# ---------------------------------------------------------------------------
# Demo stub
# ---------------------------------------------------------------------------

def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _cite(sentence: str, chunk_id: str) -> str:
    s = sentence.rstrip()
    end = s[-1] if s[-1] in ".!?" else "."
    body = s[:-1] if s[-1] in ".!?" else s
    return f"{body} [{chunk_id}]{end}"


_LIBRARY_WORDS = set("library papers paper which there any about list contain contains covers cover is are have".split())


def _library_answer(question: str, catalogue: list[dict]) -> Generation | None:
    """v2's answer to 'what is in the library' questions, from list_papers."""
    q = set(tokenize(question)) - _LIBRARY_WORDS
    if not q or any(w in question.lower() for w in ("which papers", "what papers", "list the papers", "how many papers")):
        lines = [f"{p['paper_id']} is “{p['title']}” [{p['abstract_chunk_id']}]." for p in catalogue]
        return Generation(" ".join(lines), False, "stub-extractive", "v2.txt", notes=["answered from list_papers"])
    hits = [p for p in catalogue if q & set(tokenize(p["title"]))]
    if hits:
        lines = [f"Yes: {p['paper_id']} is “{p['title']}” [{p['abstract_chunk_id']}]." for p in hits]
        return Generation(" ".join(lines), False, "stub-extractive", "v2.txt", notes=["answered from list_papers"])
    return Generation(f"{ABSTAIN_TEXT} None of the papers in the library covers that.", True, "stub-extractive",
                      "v2.txt", notes=["no title in list_papers matched the topic"])


def _calc_sentence(question: str, chunks: list[RetrievedChunk], calc: ToolCall) -> tuple[str, str] | None:
    """Rewrite the source sentence to carry the computed change. Returns (new line, source sentence)."""
    from app.planner import find_from_to

    hit = find_from_to(question, [c.model_dump() for c in chunks])
    if not hit:
        return None
    cid, sent, x, _ = hit
    delta = calc.result["result"]
    delta_txt = f"{abs(delta):g}"  # the sentence's own verb (rose, fell) carries the direction
    m = re.search(r"from " + re.escape(x) + r"( percent)?", sent)
    if not m:
        return None
    unit = " points" if m.group(1) else ""
    new = sent[: m.start()] + f"by {delta_txt}{unit}, " + sent[m.start():]
    return _cite(new, cid), sent


def _stub_generate(question: str, chunks: list[RetrievedChunk], version: str, tool_calls: list[ToolCall]) -> Generation:
    cfg = VERSIONS[version]
    if version == "v2":
        catalogue = next((c.result["papers"] for c in tool_calls if c.ok and c.name == "list_papers"), None)
        searched = any(c.name in ("search_papers", "get_chunk") for c in tool_calls)
        if catalogue is not None and not searched:
            return _library_answer(question, catalogue)
    q = set(tokenize(question))
    candidates = []  # (overlap, ratio, rank, sentence, chunk)
    for c in chunks:
        for s in _sentences(c.text):
            toks = set(tokenize(s))
            overlap = len(q & toks)
            candidates.append((overlap, overlap / max(len(q), 1), c.rank, s, c))
    candidates.sort(key=lambda x: (-x[0], x[2]))
    notes = []

    best = candidates[0] if candidates else None
    supported = bool(best and best[0] >= 2 and best[1] >= 0.3)
    wants_comparison = any(w in q for w in ("compare", "comparison", "versus", "vs", "both", "differ"))

    if cfg["abstains"] and not supported:
        notes.append("No sentence in the retrieved chunks matched the question well enough, so v2 abstains.")
        return Generation(ABSTAIN_TEXT, True, "stub-extractive", cfg["prompt"], notes=notes)

    picked, seen_chunks = [], set()
    limit = 3 if wants_comparison else 2
    for cand in candidates:
        if cand[0] == 0:
            break
        if cand[4].chunk_id in seen_chunks and wants_comparison:
            continue
        picked.append(cand)
        seen_chunks.add(cand[4].chunk_id)
        if len(picked) >= limit:
            break
    if not picked and candidates:
        picked = [candidates[0]]

    if version == "v1":
        # Typical naive behaviour: cite the top-ranked chunk for everything and
        # finish with a confident, uncited generalisation.
        top_id = chunks[0].chunk_id if chunks else "P00:c00"
        lines = [_cite(p[3], top_id) for p in picked]
        lines.append("Overall, this approach is widely considered the state of the art.")
        if not supported:
            notes.append("v1 answered although the evidence was weak.")
        notes.append("v1 cites the top-ranked chunk for every sentence.")
        text = " ".join(lines)
    else:
        lines = [_cite(p[3], p[4].chunk_id) for p in picked]
        calc = next((c for c in tool_calls if c.ok and c.name == "calculator"), None)
        if calc:
            hit = _calc_sentence(question, chunks, calc)
            if hit:
                calc_line, source = hit
                lines = [calc_line] + [_cite(p[3], p[4].chunk_id) for p in picked if p[3] != source][:1]
                notes.append(f"used the calculator result {calc.result['result']}")
        text = " ".join(lines)
    return Generation(text, False, "stub-extractive", cfg["prompt"], notes=notes)


# ---------------------------------------------------------------------------
# Live (OpenAI)
# ---------------------------------------------------------------------------

def _openai_generate(question: str, chunks: list[RetrievedChunk], version: str, tool_calls: list[ToolCall],
                     settings: Settings) -> Generation:
    from openai import OpenAI

    prompt = load_prompt(version).format(context=format_context(chunks, tool_calls), question=question)
    client = OpenAI(api_key=settings.openai_api_key)
    resp = client.chat.completions.create(
        model=settings.app_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = (resp.choices[0].message.content or "").strip()
    usage = resp.usage
    tin = getattr(usage, "prompt_tokens", 0) or 0
    tout = getattr(usage, "completion_tokens", 0) or 0
    pin, pout = PRICES.get(settings.app_model, (0.0, 0.0))
    cost = (tin * pin + tout * pout) / 1_000_000
    return Generation(
        text=text,
        abstained=is_abstention(text),
        model=settings.app_model,
        prompt_name=VERSIONS[version]["prompt"],
        tokens_in=tin,
        tokens_out=tout,
        cost_usd=round(cost, 6),
    )
