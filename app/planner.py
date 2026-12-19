"""The planner decides which tool to call next.

The agent loop is: plan -> act (run the tools) -> plan again ... until the
planner has nothing left to call, then generate.

* Demo mode: a transparent rule-based planner. v2 picks tools carefully;
  v1 behaves like a careless agent (always lists the library first, a call
  it rarely needs, searches only the top 3, and never uses the calculator),
  so the tool evals have something to catch.
* Live mode: OpenAI function calling with the schemas from app/tools.py and
  the tool-use prompt in app/prompts/tools_<version>.txt.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings, get_settings
from app.schema import ToolCall
from app.tools import TOOLS

MAX_ROUNDS = 3
PROMPTS = Path(__file__).parent / "prompts"

CHUNK_ID = re.compile(r"\bP\d{2}:c\d{2,3}\b")
LIBRARY_CUES = ("which papers", "what papers", "papers in the library", "in the library", "list the papers",
                "is there a paper", "do you have a paper", "how many papers")
CALC_CUES = ("by how much", "how much did", "how many points", "how many percentage points", "difference",
             "how much higher", "how much lower", "gain", "improve by", "increase by", "drop by")
FROM_TO = re.compile(r"from (\d+(?:\.\d+)?)( percent)?.{0,60}? to (\d+(?:\.\d+)?)")


@dataclass
class PlannedCall:
    name: str
    args: dict
    reason: str
    tool_call_id: str | None = None  # live mode: the model's id for this call


def _called(calls: list[ToolCall], name: str) -> bool:
    return any(c.name == name for c in calls)


def _search_chunks(calls: list[ToolCall]) -> list[dict]:
    out = []
    for c in calls:
        if c.ok and c.name == "search_papers":
            out.extend(c.result["chunks"])
        if c.ok and c.name == "get_chunk":
            out.append(c.result["chunk"])
    return out


def find_from_to(question: str, chunks: list[dict]) -> tuple[str, str, str, str] | None:
    """Find the best 'from X to Y' sentence for a calculation question.

    Returns (chunk_id, sentence, x, y)."""
    from app.retriever import tokenize

    q = set(tokenize(question))
    best = None
    for ch in chunks:
        for sent in re.split(r"(?<=[.!?])\s+", ch["text"]):
            m = FROM_TO.search(sent)
            if not m:
                continue
            overlap = len(q & set(tokenize(sent)))
            if best is None or overlap > best[0]:
                best = (overlap, ch["chunk_id"], sent, m.group(1), m.group(3))
    return best[1:] if best and best[0] >= 2 else None


def demo_next_calls(question: str, version: str, calls: list[ToolCall]) -> list[PlannedCall]:
    low = question.lower()
    if version == "v1":
        if not calls:
            return [PlannedCall("list_papers", {}, "v1 always looks at the catalogue first"),
                    PlannedCall("search_papers", {"query": question, "top_k": 3}, "v1 searches the top 3")]
        return []

    planned: list[PlannedCall] = []
    ids = CHUNK_ID.findall(question)
    wants_library = any(cue in low for cue in LIBRARY_CUES)
    if not calls:
        for cid in ids:
            planned.append(PlannedCall("get_chunk", {"chunk_id": cid}, f"the question names chunk {cid}"))
        if wants_library:
            planned.append(PlannedCall("list_papers", {}, "the question is about what the library contains"))
        if not ids and not wants_library:
            planned.append(PlannedCall("search_papers", {"query": question, "top_k": 6}, "find evidence for the question"))
        return planned
    # Second round: compute a difference if the question asks for one.
    comparison = any(w in low for w in ("compare", "comparison", "versus", " vs "))
    if any(cue in low for cue in CALC_CUES) and not comparison and not _called(calls, "calculator"):
        hit = find_from_to(question, _search_chunks(calls))
        if hit:
            cid, _, x, y = hit
            return [PlannedCall("calculator", {"expression": f"{y} - {x}"}, f"the question asks for a change; {cid} gives both values")]
    return []


# --- live planner (OpenAI function calling) ----------------------------------

def live_next_calls(question: str, version: str, messages: list[dict], settings: Settings) -> tuple[list[PlannedCall], list[dict]]:
    from openai import OpenAI

    if not messages:
        system = (PROMPTS / f"tools_{version}.txt").read_text(encoding="utf-8")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
    resp = OpenAI(api_key=settings.openai_api_key).chat.completions.create(
        model=settings.app_model, messages=messages, temperature=0,
        tools=[t.openai_schema() for t in TOOLS.values()],
    )
    msg = resp.choices[0].message
    planned = []
    if msg.tool_calls:
        messages = messages + [msg.model_dump(exclude_none=True)]
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": tc.function.arguments}
            planned.append(PlannedCall(tc.function.name, args, "chosen by the model", tc.id))
    return planned, messages


def next_calls(question: str, version: str, calls: list[ToolCall], messages: list[dict] | None = None,
               settings: Settings | None = None) -> tuple[list[PlannedCall], list[dict]]:
    settings = settings or get_settings()
    if settings.live:
        return live_next_calls(question, version, messages or [], settings)
    return demo_next_calls(question, version, calls), messages or []
