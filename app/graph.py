"""The CiteSure agent: plan -> act (tools) -> ... -> generate -> check.

This is the one function everything else calls: the Streamlit UI, the eval
runner, the CI gate and the traffic simulator. Every node is instrumented
three ways at once:

1. an AgentStep record (what the UI's "what the agent did" timeline shows),
   and every tool call as a ToolCall record with its arguments and result,
2. an event in runs/events.jsonl (the local flight recorder),
3. a Langfuse span inside the run's trace (when Langfuse is configured).

After the graph finishes, cheap inline guardrails (citation format, citation
exists, number fidelity) score the answer, and any failure emits a
guardrail.failed event so it can be found and turned into a golden case.
"""

from __future__ import annotations

import json
import operator
import time
from typing import Annotated, Any, Callable, TypedDict

from app import events
from app.config import get_settings
from app.generator import VERSIONS, Generation, generate
from app.planner import MAX_ROUNDS, PlannedCall, next_calls
from app.retriever import chunk_by_id, source_text
from app.schema import AgentRun, AgentStep, Citation, RetrievedChunk, ToolCall
from app.tools import call_tool
from app.tracing import RunTrace, flush, trace_run
from evals import checks, tool_checks


class State(TypedDict, total=False):
    question: str
    version: str
    run_id: str
    record: bool
    trace: Any
    round: int
    pending: list[PlannedCall]
    messages: list[dict]  # live mode: the tool-use conversation with the model
    tool_calls: Annotated[list[ToolCall], operator.add]
    retrieved: list[RetrievedChunk]
    generation: Generation
    raw_answer: str
    answer: str
    dropped: list[str]
    steps: Annotated[list[AgentStep], operator.add]


def _instrument(name: str, as_type: str) -> Callable:
    """Wrap a node so it is timed, logged as an event and traced."""

    def deco(fn: Callable[[State], tuple[dict, str, dict, dict, str]]) -> Callable[[State], dict]:
        def node(state: State) -> dict:
            started = events.now_iso()
            t0 = time.perf_counter()
            trace: RunTrace = state.get("trace") or RunTrace(None, None)
            with trace.step(name, as_type=as_type) as span:
                update, summary, inputs, outputs, status = fn(state)
                if span is not None:
                    try:
                        span.update(input=inputs, output=outputs, level="WARNING" if status != "ok" else None)
                    except Exception:
                        pass
            ms = round((time.perf_counter() - t0) * 1000, 1)
            step = AgentStep(
                name=name, status=status, started_at=started, duration_ms=ms,
                summary=summary, inputs=inputs, outputs=outputs,
            )
            if state.get("record", True):
                events.emit(f"{name}.completed", run_id=state["run_id"], duration_ms=ms, summary=summary, outputs=outputs)
            return {**update, "steps": [step]}

        return node

    return deco


def collect_chunks(tool_calls: list[ToolCall]) -> list[RetrievedChunk]:
    """Everything the tools brought back that the answer may cite, ranked."""
    ordered: list[dict] = []
    for call in tool_calls:
        if not call.ok:
            continue
        if call.name == "get_chunk":
            ordered.insert(0, {**call.result["chunk"], "score": 1.0})
        elif call.name == "search_papers":
            ordered.extend(call.result["chunks"])
        elif call.name == "list_papers":
            for p in call.result["papers"]:
                c = chunk_by_id(p["abstract_chunk_id"])
                if c:
                    ordered.append({**c.model_dump(), "score": 0.0})
    seen, out = set(), []
    for c in ordered:
        if c["chunk_id"] in seen:
            continue
        seen.add(c["chunk_id"])
        out.append(RetrievedChunk(**{**c, "rank": len(out) + 1}))
    return out


@_instrument("plan", "agent")
def plan_node(state: State):
    calls = state.get("tool_calls", [])
    rnd = state.get("round", 0) + 1
    if rnd > MAX_ROUNDS:
        planned, messages = [], state.get("messages", [])
    else:
        planned, messages = next_calls(state["question"], state["version"], calls, state.get("messages"))
    if planned:
        summary = f"Round {rnd}: decided to call " + ", ".join(f"{p.name}({_fmt_args(p.args)})" for p in planned) + "."
    else:
        summary = f"Round {rnd}: has what it needs, moving on to write the answer."
    outputs = {"planned": [{"tool": p.name, "args": p.args, "why": p.reason} for p in planned]}
    return {"pending": planned, "messages": messages, "round": rnd}, summary, {"tools_called_so_far": len(calls)}, outputs, "ok"


@_instrument("act", "chain")
def act_node(state: State):
    trace: RunTrace = state.get("trace") or RunTrace(None, None)
    made, messages = [], list(state.get("messages", []))
    for p in state.get("pending", []):
        with trace.step(f"tool:{p.name}", as_type="tool", input=p.args) as span:
            call = call_tool(p.name, p.args)
            call.reason = p.reason
            if span is not None:
                try:
                    span.update(output=call.result_summary or call.error, level=None if call.ok else "ERROR",
                                status_message=call.error)
                except Exception:
                    pass
        made.append(call)
        if p.tool_call_id:  # live mode: hand the result back to the model
            content = json.dumps(call.result if call.ok else {"error": call.error})[:6000]
            messages.append({"role": "tool", "tool_call_id": p.tool_call_id, "content": content})
        if state.get("record", True):
            events.emit("tool.called" if call.ok else "tool.failed", run_id=state["run_id"], tool=call.name,
                        args=call.args, ok=call.ok, error=call.error, summary=call.result_summary,
                        duration_ms=call.duration_ms)
    failed = [c for c in made if not c.ok]
    summary = "; ".join(f"{c.name} -> {c.result_summary if c.ok else 'FAILED: ' + str(c.error)}" for c in made)
    all_calls = state.get("tool_calls", []) + made
    outputs = {"calls": [c.model_dump(exclude={"result"}) for c in made]}
    return ({"tool_calls": made, "messages": messages, "retrieved": collect_chunks(all_calls), "pending": []},
            summary or "No tools called.", {"pending": len(made)}, outputs, "warning" if failed else "ok")


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


@_instrument("generate", "generation")
def generate_node(state: State):
    retrieved = state.get("retrieved", [])
    gen = generate(state["question"], retrieved, state["version"], state.get("tool_calls", []))
    if gen.abstained:
        summary = f"Wrote an answer with {gen.model}: abstained, the evidence did not support an answer."
    else:
        summary = f"Wrote an answer with {gen.model} using prompt {gen.prompt_name}."
    outputs = {
        "answer": gen.text, "abstained": gen.abstained, "model": gen.model, "prompt": gen.prompt_name,
        "tokens_in": gen.tokens_in, "tokens_out": gen.tokens_out, "cost_usd": gen.cost_usd, "notes": gen.notes,
    }
    inputs = {"prompt": gen.prompt_name, "context_ids": [c.chunk_id for c in retrieved]}
    return {"generation": gen, "raw_answer": gen.text}, summary, inputs, outputs, "ok"


@_instrument("check", "guardrail")
def check_node(state: State):
    ids = [c.chunk_id for c in state.get("retrieved", [])]
    cleaned, dropped = checks.drop_unretrieved_citations(state["raw_answer"], ids)
    if dropped:
        summary = f"Removed {len(dropped)} citation(s) to chunks that were never retrieved: {', '.join(dropped)}."
        status = "warning"
        if state.get("record", True):
            for cid in dropped:
                events.emit("citation.dropped", run_id=state["run_id"], chunk_id=cid)
    else:
        summary = "Every citation points at a chunk a tool brought back."
        status = "ok"
    return {"answer": cleaned, "dropped": dropped}, summary, {"retrieved_ids": ids}, {"dropped": dropped}, status


def _after_plan(state: State) -> str:
    return "act" if state.get("pending") else "generate"


def _build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError:  # pragma: no cover - keeps the app usable without langgraph
        return None
    g = StateGraph(State)
    g.add_node("plan", plan_node)
    g.add_node("act", act_node)
    g.add_node("generate", generate_node)
    g.add_node("check", check_node)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", _after_plan, {"act": "act", "generate": "generate"})
    g.add_edge("act", "plan")
    g.add_edge("generate", "check")
    g.add_edge("check", END)
    return g.compile()


_GRAPH = _build_graph()

PIPELINE = [
    ("plan", "Decide which tool to call next (search, fetch a chunk, list the library, calculate), or stop"),
    ("act", "Run the chosen tools, validate their arguments and record every call; then plan again"),
    ("generate", "Write an answer that cites a chunk after every claim, using the tool results"),
    ("check", "Drop any citation to a chunk that no tool brought back"),
]


def _run_graph(state: State) -> State:
    if _GRAPH is not None:
        return _GRAPH.invoke(state, {"recursion_limit": 25})
    state = {**state, "tool_calls": [], "steps": []}
    while True:
        up = plan_node(state)
        state = {**state, **{k: v for k, v in up.items() if k != "steps"}, "steps": state["steps"] + up["steps"]}
        if not state.get("pending"):
            break
        up = act_node(state)
        state = {**state, **{k: v for k, v in up.items() if k not in ("steps", "tool_calls")},
                 "tool_calls": state["tool_calls"] + up["tool_calls"], "steps": state["steps"] + up["steps"]}
    for node in (generate_node, check_node):
        up = node(state)
        state = {**state, **{k: v for k, v in up.items() if k != "steps"}, "steps": state["steps"] + up["steps"]}
    return state


def inline_guardrails(run: AgentRun) -> tuple[dict[str, float], dict[str, str]]:
    """Cheap code checks on every live answer (no model calls)."""
    chunk_text = {c.chunk_id: source_text(c) for c in run.retrieved}
    ids = list(chunk_text)
    raw = next((s.outputs.get("answer", "") for s in run.steps if s.name == "generate"), run.answer)
    results = [
        checks.citation_format(run.answer, run.abstained),
        checks.citation_exists(raw, ids),  # on the raw answer: did the model invent a source?
        checks.number_fidelity(run.answer, chunk_text, tool_checks.computed_numbers(run.tool_calls)),
        *tool_checks.all_tool_checks(run.tool_calls, run.answer, run.abstained).values(),
    ]
    return {r.name: r.score for r in results}, {r.name: r.reason for r in results if not r.passed}


def answer(question: str, version: str | None = None, session_id: str | None = None, record: bool = True) -> AgentRun:
    """Answer one question and return the full, inspectable run."""
    settings = get_settings()
    version = version or settings.app_version
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}; choose from {list(VERSIONS)}")
    run_id = events.new_id("run")
    t0 = time.perf_counter()
    if record:
        events.emit("run.started", run_id=run_id, question=question, version=version, session_id=session_id)

    with trace_run(question, session_id) as trace:
        try:
            state = _run_graph({"question": question, "version": version, "run_id": run_id, "record": record, "trace": trace, "steps": [], "tool_calls": [], "retrieved": []})
        except Exception as exc:
            if record:
                events.emit("run.failed", run_id=run_id, question=question, error=repr(exc), trace_url=trace.url)
            trace.update(output={"error": repr(exc)}, level="ERROR")
            flush()
            raise
        gen: Generation = state["generation"]
        final = state["answer"]
        run = AgentRun(
            run_id=run_id,
            trace_id=trace.trace_id,
            trace_url=trace.url,
            created_at=events.now_iso(),
            app_version=version,
            mode=settings.mode,
            session_id=session_id,
            question=question,
            answer=final,
            abstained=gen.abstained,
            citations=[Citation(sentence=s, chunk_ids=checks.cited_ids(s)) for s in checks.sentences(final)],
            retrieved=state.get("retrieved", []),
            dropped_citations=state["dropped"],
            tool_calls=state.get("tool_calls", []),
            steps=state["steps"],
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
            tokens=gen.tokens_in + gen.tokens_out,
            cost_usd=gen.cost_usd,
        )
        scores, failures = inline_guardrails(run)
        run.scores = scores
        trace.update(output={"answer": final, "abstained": gen.abstained})
        for name, value in scores.items():
            trace.score(f"guardrail.{name}", value)

    if record:
        for name, reason in failures.items():
            events.emit("guardrail.failed", run_id=run_id, check=name, reason=reason, trace_url=run.trace_url)
        events.emit(
            "run.completed", run_id=run_id, question=question, answer=final, abstained=gen.abstained,
            version=version, scores=scores, latency_ms=run.latency_ms, cost_usd=run.cost_usd,
            tokens=run.tokens, trace_url=run.trace_url, session_id=session_id,
            run=run.model_dump(mode="json"),
        )
    flush()
    return run


def record_feedback(run_id: str, value: int, comment: str = "", trace_url: str | None = None, trace_id: str | None = None) -> None:
    """Thumbs up (1) or down (0) from the UI: an event plus a Langfuse score."""
    from app.tracing import score_trace

    events.emit("feedback.received", run_id=run_id, value=value, comment=comment, trace_url=trace_url)
    score_trace(trace_id, "user_feedback", value, comment or None)
