# Events

Every run writes events to `runs/events.jsonl` (one JSON object per line).
They work with no keys at all, and they are what the Trace, Golden and Go
live pages read. With Langfuse on, the same run is also a trace, and the
events carry its `trace_url`.

Each event has: `event_id`, `ts` (UTC), `type`, `run_id`, `app_version`,
`mode`, `env` and a `payload`.

| Type | Emitted by | Payload | Read by |
|---|---|---|---|
| `run.started` | `answer()` | question, version, session_id | Trace page timeline |
| `plan.completed` | plan node | summary, planned calls | Trace page |
| `tool.called` | act node | tool, args, summary, duration_ms | Trace page, tool dashboard |
| `tool.failed` | act node | tool, args, error | Trace page filter, review queue |
| `act.completed` | act node | calls in that round | Trace page |
| `generate.completed` | generate node | answer, model, prompt, tokens, cost | Trace page |
| `check.completed` | check node | dropped citations | Trace page |
| `citation.dropped` | check node | chunk_id | review queue |
| `guardrail.failed` | `answer()` | check, reason, trace_url | review queue, export_failures |
| `run.completed` | `answer()` | full run, scores, latency, cost | every page |
| `run.failed` | `answer()` | error, trace_url | Trace page "run failed" filter |
| `feedback.received` | thumbs buttons | value (1/0), comment | dashboard, export_failures |
| `eval.case_failed` | eval runner | case_id, failed checks, attribution | history |
| `golden.case_added` | promote_candidates | case_id, source, dataset_version | golden health |

On Streamlit Community Cloud the disk is not permanent, so in production
Langfuse is the record of truth; the event log is the local and demo record.
To keep events in production, point `CITESURE_RUNS_DIR` at a mounted volume or
replace `events.emit` with a write to a database.
