# Architecture

CiteSure has three layers: the agent users talk to, the monitoring that
watches it, and the pre-launch gate every change must pass.

```
            ┌──────────── 1. The agent (app/graph.py, LangGraph) ────────────┐
question ─► │ plan ─► act (tools) ─► plan ─► … ─► generate ─► check │ ─► answer
            └──────┬──────────────────────┬───────────────────────────────┘
                   │ every step and tool call
     ┌─────────────▼───────────┐   ┌──────▼────────────────┐
     │ Event log               │   │ Langfuse trace        │   2. Monitoring
     │ runs/events.jsonl       │   │ agent/tool/generation │
     │ (always on)             │   │ spans + scores        │
     └─────────────┬───────────┘   └──────┬────────────────┘
                   │ guardrail failures, thumbs-down, online judge
                   ▼
           Weekly review ─► candidates ─► golden set (data/golden.jsonl)
                                               │
     3. Gate: evals/runner.py + tests/evals ◄──┘   on every PR (smoke) and main/nightly (all)
                                               │
                                     Streamlit Cloud deploy
```

## The agent

| Node | Code | What it does |
|---|---|---|
| plan | `app/planner.py` | Picks the next tool calls, or stops. Rule based in demo mode, OpenAI function calling in live mode. At most 3 rounds. |
| act | `app/tools.py` | Validates arguments with pydantic, runs the tools, records a `ToolCall` per call. |
| generate | `app/generator.py` | Writes the answer from the chunks the tools returned (plus calculator results and the catalogue). v1 and v2 prompts in `app/prompts/`. |
| check | `evals/checks.py` | Removes citations to chunks no tool returned. |

After the graph, `inline_guardrails` scores every answer with code checks
(citation format, citation exists, number fidelity, tool args, tool success,
tool result used, tool efficiency). Failures emit `guardrail.failed`.

## Two modes

| | Demo (no keys) | Live (OPENAI_API_KEY set) |
|---|---|---|
| Retrieval | BM25 over `data/sample_corpus.jsonl` | Qdrant local mode + OpenAI embeddings (after `make ingest`), BM25 fallback |
| Planner | Rules | OpenAI function calling, `app/prompts/tools_<version>.txt` |
| Generator | Deterministic extractive stub that mimics v1's and v2's behaviour | OpenAI chat with `app/prompts/v1.txt` or `v2.txt` |
| Judges | Word-overlap heuristic, labelled "heuristic" | LLM judges in `evals/prompts/`, calibrated with `make calibrate` |
| Tracing | Event log | Event log + Langfuse (when its keys are set) |

## Folder map

```
citesure/
├── streamlit_app.py          entry point (Streamlit navigation)
├── app/                      the agent
│   ├── config.py             settings, modes, launch bars
│   ├── schema.py             pydantic records: Chunk, ToolCall, AgentRun, GoldenCase, JudgeLabel
│   ├── graph.py              LangGraph: plan -> act -> ... -> generate -> check; inline guardrails
│   ├── planner.py            which tool next (rules or OpenAI function calling)
│   ├── tools.py              search_papers, get_chunk, list_papers, calculator
│   ├── retriever.py          BM25 and Qdrant
│   ├── generator.py          v1 / v2 answer writing (stub or OpenAI)
│   ├── events.py             the event log
│   ├── tracing.py            Langfuse wrapper (no-op without keys)
│   ├── ingest.py             PDFs -> chunks -> corpus file and Qdrant
│   └── prompts/              v1.txt, v2.txt, tools_v1.txt, tools_v2.txt
├── ui/                       Streamlit pages: ask, how it works, trace, golden, evals, go live
├── evals/                    checks.py, tool_checks.py, judges.py, runner.py, golden_quality.py,
│                             calibrate_judge.py, run_experiment.py, prompts/
├── scripts/                  build_golden, validate_golden, promote_candidates, export_failures,
│                             simulate_traffic, upload_golden
├── data/                     sample_corpus.jsonl, papers.csv, golden.jsonl, judge_labels.jsonl, CHANGELOG.md
├── tests/                    unit tests; tests/evals is the CI gate
├── docs/                     this folder
└── .github/workflows/evals.yml
```
