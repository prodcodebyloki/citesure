"""The event log: CiteSure's own flight recorder.

Every run emits a short stream of events (run started, chunks retrieved,
answer generated, citation dropped, guardrail failed, feedback received...).
They are appended to runs/events.jsonl, which gives you three things even
with no API keys at all:

1. The "Trace a run" page can replay exactly what the agent did.
2. Failures can be found by event type (for example every guardrail.failed)
   and exported as golden dataset candidates.
3. When Langfuse is configured, the same run also lands there as a trace,
   and the event carries the trace URL so you can jump across.

Event types (keep this list in sync with docs/EVENTS.md):

    run.started          a question arrived
    plan.completed       the planner chose the next tool calls (or chose to stop)
    act.completed        a round of tool calls finished
    tool.called          one tool call succeeded (name, args, result summary)
    tool.failed          one tool call failed (bad arguments or an error)
    generate.completed   the model (or stub) wrote an answer
    check.completed      the citation post-check ran
    citation.dropped     a citation pointed at a chunk that was not retrieved
    guardrail.failed     an inline check failed on a live answer
    run.completed        final answer, scores, latency and cost
    run.failed           an exception stopped the run
    feedback.received    a user pressed thumbs up or down
    eval.case_failed     an offline eval case failed a check
    golden.case_added    a case was added to the golden dataset
"""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from app.config import get_settings

_LOCK = threading.Lock()

EVENT_TYPES = [
    "run.started",
    "plan.completed",
    "act.completed",
    "tool.called",
    "tool.failed",
    "generate.completed",
    "check.completed",
    "citation.dropped",
    "guardrail.failed",
    "run.completed",
    "run.failed",
    "feedback.received",
    "eval.case_failed",
    "golden.case_added",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_id(prefix: str = "run") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def emit(event_type: str, run_id: str | None = None, path: Path | None = None, **payload: Any) -> dict:
    """Append one event to the log and return it."""
    if event_type not in EVENT_TYPES:
        raise ValueError(f"unknown event type {event_type!r}")
    settings = get_settings()
    path = path or settings.events_path
    event = {
        "event_id": new_id("evt"),
        "ts": now_iso(),
        "type": event_type,
        "run_id": run_id,
        "app_version": settings.app_version,
        "mode": settings.mode,
        "env": settings.environment,
        "payload": payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, default=str) + "\n")
    return event


def read_events(path: Path | None = None) -> list[dict]:
    path = path or get_settings().events_path
    if not path.exists():
        return []
    events = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return events


def events_for_run(run_id: str, events: Iterable[dict] | None = None) -> list[dict]:
    events = read_events() if events is None else events
    return [e for e in events if e.get("run_id") == run_id]


def completed_runs(events: Iterable[dict] | None = None) -> list[dict]:
    """The run.completed / run.failed events, newest first."""
    events = read_events() if events is None else events
    runs = [e for e in events if e["type"] in ("run.completed", "run.failed")]
    return sorted(runs, key=lambda e: e["ts"], reverse=True)
