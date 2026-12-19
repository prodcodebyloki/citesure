"""Tool evals: did the agent use its tools well?

Five checks, all code (no judge needed), each mapped to a way tool use fails:

    tool_selection   the tools the case needs were called        (wrong or missing tool)
    tool_args        arguments were valid, and expected results   (bad arguments, wrong numbers fed in)
                     came back (e.g. the calculator's answer)
    tool_success     every validly-called tool ran without error  (broken tool, bad id)
    tool_result_used each successful call shows up in the answer  (called but ignored)
    tool_efficiency  no unneeded, repeated or excess calls        (wasted latency and cost)

Offline evals pass the golden case's expectations (expected_tools,
max_tool_calls, expected_tool_results). Inline guardrails on live traffic run
the checks that need no expectations.
"""

from __future__ import annotations

import json

from app.schema import ToolCall
from evals.checks import CheckResult, cited_ids

INLINE_MAX_CALLS = 4


def computed_numbers(calls: list[ToolCall]) -> set[str]:
    out = set()
    for c in calls:
        if c.ok and c.name == "calculator":
            out |= {f"{c.result['result']:g}", f"{abs(c.result['result']):g}"}
    return out


def tool_selection(calls: list[ToolCall], expected: list[str]) -> CheckResult:
    called = {c.name for c in calls}
    missing = [t for t in expected if t not in called]
    return CheckResult("tool_selection", not missing,
                       f"never called: {', '.join(missing)}" if missing else f"called {', '.join(sorted(called)) or 'nothing'}")


def tool_args(calls: list[ToolCall], expected_results: dict[str, dict] | None = None) -> CheckResult:
    bad = [f"{c.name}: {c.error}" for c in calls if not c.args_valid]
    for name, want in (expected_results or {}).items():
        got = [c for c in calls if c.name == name and c.ok]
        for key, value in want.items():
            if not any(_close(c.result.get(key), value) for c in got):
                seen = [c.result.get(key) for c in got] or "no successful call"
                bad.append(f"{name}.{key} expected {value}, got {seen}")
    return CheckResult("tool_args", not bad, "; ".join(bad) or "arguments valid, results as expected")


def _close(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return a == b


def tool_success(calls: list[ToolCall]) -> CheckResult:
    failed = [f"{c.name}: {c.error}" for c in calls if c.args_valid and not c.ok]
    return CheckResult("tool_success", not failed, "; ".join(failed) or "every call succeeded")


def tool_result_used(calls: list[ToolCall], answer: str, abstained: bool) -> CheckResult:
    cited = set(cited_ids(answer))
    low = answer.lower()
    unused = []
    for c in calls:
        if not c.ok:
            continue
        if c.name == "search_papers":
            used = abstained or bool(cited & {ch["chunk_id"] for ch in c.result["chunks"]})
        elif c.name == "get_chunk":
            used = c.result["chunk"]["chunk_id"] in cited
        elif c.name == "list_papers":
            used = abstained or any(p["paper_id"].lower() in low or p["title"].lower() in low for p in c.result["papers"])
        elif c.name == "calculator":
            used = f"{abs(c.result['result']):g}" in answer
        else:
            used = True
        if not used:
            unused.append(c.name)
    return CheckResult("tool_result_used", not unused,
                       f"result not used: {', '.join(unused)}" if unused else "every tool result shows up in the answer")


def tool_efficiency(calls: list[ToolCall], expected: list[str] | None = None, max_calls: int | None = None) -> CheckResult:
    problems = []
    limit = max_calls or INLINE_MAX_CALLS
    if len(calls) > limit:
        problems.append(f"{len(calls)} calls, more than {limit}")
    keys = [(c.name, json.dumps(c.args, sort_keys=True)) for c in calls]
    if len(set(keys)) < len(keys):
        problems.append("repeated an identical call")
    if expected is not None:
        extra = sorted({c.name for c in calls} - set(expected))
        if extra:
            problems.append(f"unneeded: {', '.join(extra)}")
    return CheckResult("tool_efficiency", not problems, "; ".join(problems) or f"{len(calls)} call(s), none wasted")


def all_tool_checks(calls, answer, abstained, expected=None, max_calls=None, expected_results=None) -> dict[str, CheckResult]:
    results = [
        tool_args(calls, expected_results),
        tool_success(calls),
        tool_result_used(calls, answer, abstained),
        tool_efficiency(calls, expected, max_calls),
    ]
    if expected is not None:
        results.insert(0, tool_selection(calls, expected))
    return {r.name: r for r in results}
