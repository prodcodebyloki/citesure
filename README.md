# CiteSure: an eval-first research-paper agent

**A research-paper Q&A agent that must cite a source after every claim, plus the eval system that catches it when it's wrong.** It uses tools, runs an agent loop on LangGraph, traces every step in Langfuse, tests against a versioned golden dataset, and blocks a regressing pull request in CI. You can trace any wrong answer to its cause on screen in the Streamlit app.

`Python 3.11` · `LangGraph` · `OpenAI` · `Langfuse` · `DeepEval` · `Qdrant` · `Streamlit` · `GitHub Actions`

> **Live demo:** not deployed yet. After deployment, put the Streamlit Community Cloud link here (see [Deploy](#deploy-to-streamlit-community-cloud)).
> **Video walkthrough:** link here once it's recorded.

---

## Contents

1. [Why this project](#why-this-project)
2. [Screenshots](#screenshots)
3. [Tech stack](#tech-stack)
4. [How it works, end to end](#how-it-works-end-to-end)
5. [How it is orchestrated](#how-it-is-orchestrated)
6. [Evals: what is measured and the launch bars](#evals-what-is-measured-and-the-launch-bars)
7. [The golden dataset](#the-golden-dataset)
8. [When an answer is wrong: tracing it](#when-an-answer-is-wrong-tracing-it)
9. [Project structure](#project-structure)
10. [Setup](#setup)
11. [Configuration](#configuration)
12. [Commands](#commands)
13. [Deploy to Streamlit Community Cloud](#deploy-to-streamlit-community-cloud)
14. [Going live with real models and Langfuse](#going-live-with-real-models-and-langfuse)
15. [Honest notes and limits](#honest-notes-and-limits)
16. [What's next](#whats-next)

---

## Why this project

For a research assistant, a wrong citation is worse than no answer. Researchers check sources, and one invented reference costs more trust than ten slow replies. CiteSure treats that as the product requirement:

- Every factual sentence must end with a citation like `[P03:c02]` (paper 3, chunk 2).
- When the papers don't say, the agent must say so instead of guessing.
- Every change must prove, on a golden dataset and in CI, that it hasn't made either of those worse.

It ships **two versions on purpose**. v1 is naive: few chunks, no abstention, wasteful tool use. v2 is the fixed version. The eval system's job is to catch v1 and let v2 through, and it does.

## Screenshots

Add these after the first run (`make run`). Save the images in `docs/images/`.

| Ask CiteSure: answer, citations, tool calls, step timeline | Trace a run: diagnose a wrong answer |
|---|---|
| ![Ask page](docs/images/ask.png) | ![Trace page](docs/images/trace.png) |
| **Evals and the gate: v2 passes, v1 blocked** | **Go live and monitor: dashboard by version** |
| ![Evals page](docs/images/evals.png) | ![Go live page](docs/images/go_live.png) |

## Tech stack

| Layer | Tool | Why this one |
|---|---|---|
| Language and env | Python 3.11+, venv, pip, Make | Simple, reproducible; `requirements.lock.txt` pins the tested versions |
| Agent orchestration | **LangGraph** | The agent is an explicit graph (plan → act → … → generate → check). Each node becomes a clean span in the trace, and the loop is visible, not hidden in a framework |
| Models | **OpenAI** (`gpt-4.1-mini` for answers, a stronger model for judges) | Function calling for tool use; a separate, stronger judge model reduces self-preference bias. Both are configurable |
| Tools | Plain Python + **pydantic** argument models | Every tool call is validated before it runs, so bad arguments are a measured failure, not a crash |
| Retrieval | **Qdrant** (local mode) + OpenAI embeddings; **BM25** fallback | Qdrant needs no server and uses the same API as production. BM25 keeps the demo working with no keys |
| PDF parsing | **pypdf** | Section-aware chunking of arXiv PDFs |
| Tracing and observability | **Langfuse** (Cloud or self-hosted) + a local JSONL **event log** | Langfuse gives traces, scores, datasets, experiments and online judges. The event log keeps everything visible with no account at all |
| Offline evals | Plain Python checks, binary **LLM judges**, **DeepEval** | Use code wherever a rule works (free, exact). Judges are binary and one per failure mode. DeepEval fits the pytest-style CI gate |
| CI gate | **pytest** + **GitHub Actions** | Each launch bar is its own test, so a red build names the harm it protects against |
| UI | **Streamlit** (multipage, `st.navigation`) | One Python codebase for the chat, the trace viewer, the eval scorecards and the dashboard; free hosting |
| Hosting | **Streamlit Community Cloud**, Langfuse Cloud | Free tiers; deploys from the GitHub repo |
| Quality | **ruff** | Lint in CI |

## How it works, end to end

What happens when a researcher asks *"By how much did recall at 6 improve with section-aware chunking?"*:

1. **Plan.** The planner reads the question and picks tools. Here: `search_papers` to find evidence.
2. **Act.** The tool runs. Its arguments are validated, and the call is recorded with its result, timing and the planner's reason. It is logged as a `tool.called` event and traced as a Langfuse `tool` span.
3. **Plan again.** The question asks for a change between two numbers, and a chunk says "rose from 0.71 to 0.88". So the planner calls `calculator("0.88 - 0.71")`.
4. **Act.** The calculator returns `0.17`.
5. **Plan again.** Nothing left to call, so the loop stops (it allows at most 3 rounds).
6. **Generate.** The answer is written from the retrieved chunks and the tool results, with a citation after every sentence: *"…recall at 6 rose by 0.17, from 0.71 … to 0.88 … [P01:c03]."*
7. **Check.** Any citation to a chunk no tool returned is removed.
8. **Guardrails.** Cheap code checks score the answer and the tool calls: citation format, citation exists, number fidelity, tool arguments, tool success, tool result used and tool efficiency. A failure emits `guardrail.failed`.
9. **Record.** The run is saved to the event log and, when configured, to Langfuse with its scores. The UI shows the answer, the clickable citations, the tool calls, every step, check badges, a trace link and thumbs up/down.
10. **Learn.** Thumbs-down, guardrail failures and low online-judge scores go to a weekly review. Confirmed failures become golden cases, and the next pull request is gated on them.

## How it is orchestrated

### The agent loop (LangGraph)

```mermaid
flowchart LR
    Q([Question]) --> P[plan<br/>pick next tools or stop]
    P -- tools chosen --> A[act<br/>validate args, run tools,<br/>record ToolCall]
    A -- loop, max 3 rounds --> P
    P -- nothing left --> G[generate<br/>cited answer, v1 or v2 prompt]
    G --> C[check<br/>drop unretrieved citations]
    C --> R([Answer + scores + trace])
```

| Node | Code | Demo mode (no keys) | Live mode (`OPENAI_API_KEY`) |
|---|---|---|---|
| plan | `app/planner.py` | Transparent rules | OpenAI function calling with `app/prompts/tools_<version>.txt` |
| act | `app/tools.py` | Same tools | Same tools; results are fed back to the model |
| generate | `app/generator.py` | Deterministic extractive stub that behaves like v1 or v2 | OpenAI with `app/prompts/v1.txt` or `v2.txt` |
| check | `evals/checks.py` | Same | Same |

### The tools

| Tool | Arguments | Use |
|---|---|---|
| `search_papers` | query, top_k | Find evidence (the default) |
| `get_chunk` | chunk_id, e.g. `P02:c03` | The question names a chunk |
| `list_papers` | none | "Which papers…", "Is there a paper on…" |
| `calculator` | expression (numbers and `+ - * /` only) | Differences and ratios between reported results |

### The whole system

```mermaid
flowchart TB
    subgraph App[1. The app users see]
      U[Researcher in Streamlit] --> AG[Agent loop]
      AG --> U
    end
    subgraph Obs[2. Watching it in production]
      EV[(Event log<br/>runs/events.jsonl)]
      LF[(Langfuse traces<br/>spans + scores)]
      GR[Inline guardrails]
      OJ[Online LLM judge<br/>on 20% of traces]
      FB[Thumbs up/down]
      RQ[Weekly review queue]
    end
    subgraph Gate[3. Pre-launch gate]
      GD[(Golden dataset<br/>data/golden.jsonl)]
      EVS[Answer checks, tool checks,<br/>binary judges]
      CI[GitHub Actions:<br/>smoke on PR, full on main + nightly]
      DEP[Streamlit Cloud deploy]
    end
    AG --> EV & LF & GR
    LF --> OJ
    U --> FB
    GR & OJ & FB --> RQ
    RQ -- confirmed failures become cases --> GD
    GD --> EVS --> CI --> DEP --> U
```

### Tracing, twice

- **Event log (always on).** `runs/events.jsonl` records `run.started`, `plan.completed`, `tool.called` / `tool.failed`, `act.completed`, `generate.completed`, `check.completed`, `citation.dropped`, `guardrail.failed`, `run.completed` / `run.failed`, `feedback.received`, `eval.case_failed` and `golden.case_added`. The Trace page reads it. See [docs/EVENTS.md](docs/EVENTS.md).
- **Langfuse (when keys are set).** One trace per question: an `agent` root with `plan`, `act` (a `tool` child per call, marked ERROR if it fails), `generate` and `check`. It is tagged with `app_version` and the mode, with session and user ids, and carries `guardrail.*` and `user_feedback` scores. The tracing wrapper never breaks a user's request if Langfuse is unreachable.

### From a change to production

```mermaid
flowchart LR
    F[Fix on a branch] --> L[make eval locally] --> PR[Pull request]
    PR --> S{CI: smoke split<br/>+ unit tests<br/>+ golden validation}
    S -- red --> F
    S -- green --> M[Merge to main] --> FULL[CI: full regression]
    FULL --> D[Streamlit Cloud redeploys] --> W[Dashboard by app_version]
    W -- drop after deploy --> RB[Revert the commit]
```

## Evals: what is measured and the launch bars

Retrieval, generation and tool use are measured separately. Code is used wherever a rule works. Every LLM judge is binary and focused on one failure mode.

| Check | Harm it guards against | How | Bar |
|---|---|---|---|
| citation_format | Uncited claims | Code (regex) | 100% |
| citation_exists | Made-up sources | Code | 100% |
| number_fidelity | Made-up numbers | Code (calculator results allowed) | 95% |
| citation_support | Citing a chunk that doesn't say it | Binary judge, per sentence | 90% |
| abstention | Guessing when the papers don't say | Judge + `should_abstain` label | 90% |
| answer_correctness | Wrong answer | Expected facts (live: G-Eval) | 80% |
| recall_at_k | Evidence never retrieved | Code vs gold chunks | 85% |
| tool_selection | Missing or wrong tool | Code vs `expected_tools` | 95% |
| tool_args | Bad arguments, wrong values | Code | 100% |
| tool_success | Failed calls | Code | 98% |
| tool_result_used | Tool called, result ignored | Code | 90% |
| tool_efficiency | Unneeded, repeated or excess calls | Code | 90% |

**Release rule:** every bar is met, no slice falls below 70%, and no answer cites a chunk that was never retrieved. The bars are examples to agree with a team, and each maps to a user harm.

The runner also reports a **slice scorecard** (pass rate per question type, location, hops, phrasing and source), **bootstrap 95% intervals** (with a small set, a 5-point swing can be noise) and **failure attribution**: tool use, retrieval or generation.

Results on the seed set in demo mode:

| | v1 (naive) | v2 (fixed) |
|---|---|---|
| Smoke split (13 cases), pass all checks | 0%, gate blocked | 100%, gate passes |
| Full set (25 cases), pass all checks | 0% | 96% (one holdout retrieval miss, left in on purpose) |

Replace these with your live-mode numbers.

**Judge calibration** (`make calibrate`) reports the judge's true positive and true negative rates against human labels on a held-out split. The demo heuristic judge fails it on purpose. That shows why you measure a judge before trusting it.

## The golden dataset

`data/golden.jsonl` holds one case per line, validated by a pydantic schema and mirrored to the Langfuse dataset `citesure-golden` under the same ids.

```mermaid
flowchart LR
    EA[Error analysis:<br/>read 30 traces] --> DIM[Dimensions:<br/>type, location, hops,<br/>phrasing, tools]
    DIM --> H[Hand-written cases]
    DIM --> SY[Synthetic drafts:<br/>tuple → chunk → question]
    H & SY --> QC[Quality checks]
    QC --> REV[Human review]
    REV --> VS[Version + splits]
    VS --> USE[CI gate, experiments,<br/>judge calibration]
    USE --> PROD[Production failures]
    PROD -- candidates --> QC
```

- **Fields:** question, expected answer and facts, gold chunks and a verbatim evidence quote, should_abstain and expected behaviour, **expected_tools / max_tool_calls / expected_tool_results**, tags, split, source, version and reviewer.
- **Quality checks** (`make validate`, run in CI): schema, evidence quote found verbatim, truly unanswerable, no leakage of the chunk's wording, no near-duplicates, slice balance, reviewer filled in.
- **Splits:** `smoke` (the PR gate), `dev` (tune on it), `holdout` (only before a release), `adversarial` (false premises, injected instructions, papers not in the library).
- **Versioning:** adding cases is a minor bump and changing a label is a major bump, logged in `data/CHANGELOG.md`. Every eval report records both the dataset version and the app version.
- **Growth:** failures found on the Trace page or by `make export-failures` become candidates. A person writes the expected answer, then `make promote` adds the case as `source: production`.

More in [docs/GOLDEN_DATASET.md](docs/GOLDEN_DATASET.md) and [docs/TOOLS_AND_TOOL_EVALS.md](docs/TOOLS_AND_TOOL_EVALS.md).

## When an answer is wrong: tracing it

1. **Spot it:** a red badge, a thumbs-down, a low online-judge score or a failed eval case.
2. **Open the run** on **Trace a run** (filter by guardrail failed, thumbs-down, abstained or crashed), or follow the Langfuse link.
3. **Read** the Steps, Tool calls, Event timeline and Retrieved chunks tabs.
4. **Diagnose:** the page runs every check and judge and says whose fault it is. It's tool use if the planner picked the wrong tools, sent bad arguments or ignored a result. It's retrieval if the gold chunk never arrived. It's generation if the evidence was there and the answer misused it.
5. **Make it a test:** save the run as a candidate, then `make promote`.
6. **Fix, prove, ship:** `make eval`, then open a PR. CI must go green before the merge.

The full runbook is in [docs/TRACING_RUNBOOK.md](docs/TRACING_RUNBOOK.md).

## Project structure

```
citesure/
├── streamlit_app.py          # entry point (Streamlit navigation)
├── app/                      # the agent
│   ├── config.py             # settings, demo/live mode, launch bars
│   ├── schema.py             # pydantic records: Chunk, ToolCall, AgentRun, GoldenCase, JudgeLabel
│   ├── graph.py              # LangGraph loop + inline guardrails
│   ├── planner.py            # which tool next (rules or OpenAI function calling)
│   ├── tools.py              # search_papers, get_chunk, list_papers, calculator
│   ├── retriever.py          # BM25 and Qdrant
│   ├── generator.py          # v1 / v2 answer writing
│   ├── events.py             # event log
│   ├── tracing.py            # Langfuse wrapper (no-op without keys)
│   ├── ingest.py             # PDFs → chunks → corpus + Qdrant
│   └── prompts/              # v1.txt, v2.txt, tools_v1.txt, tools_v2.txt
├── ui/                       # pages: ask, how it works, trace, golden, evals, go live
├── evals/                    # checks, tool_checks, judges, runner, golden_quality,
│                             # calibrate_judge, run_experiment, judge prompts
├── scripts/                  # build_golden, validate_golden, promote_candidates,
│                             # export_failures, simulate_traffic, upload_golden
├── data/                     # sample corpus, papers.csv, golden.jsonl, judge_labels.jsonl, CHANGELOG.md
├── tests/                    # unit tests; tests/evals is the CI gate
├── docs/                     # architecture, events, tools, golden set, runbook, going live
├── .github/workflows/evals.yml
├── requirements.txt          # app
├── requirements-dev.txt      # app + evals + tests + tooling
└── requirements.lock.txt     # exact tested versions
```

## Setup

You need Python 3.11 or newer. No API keys are needed to start.

```bash
git clone https://github.com/<you>/citesure.git
cd citesure
make setup        # .venv + requirements-dev.txt + .env from .env.example
make run          # http://localhost:8501
```

Without `make`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements-dev.txt  # or requirements.lock.txt for the exact tested versions
cp .env.example .env                 # Windows: copy .env.example .env
streamlit run streamlit_app.py
```

To check it works:

```bash
make test       # unit tests + golden validation + eval gate (smoke split)
make eval       # scorecards: v2 passes, v1 is blocked
make simulate   # ~100 simulated questions to fill the dashboard and trace list
```

## Configuration

All settings come from `.env` locally, or from Streamlit secrets when deployed.

| Variable | Default | Meaning |
|---|---|---|
| `CITESURE_MODE` | `auto` | `auto` goes live when `OPENAI_API_KEY` is set; `demo` and `live` force a mode |
| `CITESURE_APP_VERSION` | `v2` | Which agent version the app serves |
| `CITESURE_ENV` | `local` | `local`, `ci` or `production`; tags traces and events |
| `OPENAI_API_KEY` | (empty) | Turns on live answers, the planner and judges |
| `CITESURE_APP_MODEL` / `CITESURE_JUDGE_MODEL` | `gpt-4.1-mini` / `gpt-4.1` | Model choices |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST` | (empty) | Turns on Langfuse tracing |
| `CITESURE_CORPUS` | `data/sample_corpus.jsonl` | Point at `data/corpus_v2.jsonl` after `make ingest` |
| `CITESURE_RUNS_DIR` | `runs` | Where the event log and eval reports go |

## Commands

| Command | What it does |
|---|---|
| `make setup` / `make run` | Install / start the app |
| `make test` | Unit tests + golden validation + eval gate |
| `make gate` | The CI gate alone (`EVAL_SPLIT=all make gate` for everything) |
| `make eval` / `make eval-full` | Scorecards v2 vs v1 / all splits |
| `make compare` | v1 vs v2 experiment (in Langfuse when keys are set) |
| `make validate` | Golden-set quality checks |
| `make calibrate` | Judge TPR / TNR on held-out human labels |
| `make build-golden` | 40 synthetic drafts from dimension tuples |
| `make export-failures` / `make promote` | Production failures → candidates → golden cases |
| `make upload-golden` | Push the set to the Langfuse dataset |
| `make simulate` | Simulated launch traffic |
| `make ingest` | Real PDFs in `data/papers/` → chunks (+ Qdrant) |
| `make lint` | ruff |

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub. Private repos work too.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app**.
3. Pick the repo, branch `main`, main file `streamlit_app.py`. Under **Advanced settings**, choose Python 3.11.
4. Paste the secrets in TOML. All are optional; with none, the app runs in demo mode:
   ```toml
   CITESURE_APP_VERSION = "v2"
   CITESURE_ENV = "production"
   OPENAI_API_KEY = "sk-..."
   LANGFUSE_PUBLIC_KEY = "pk-lf-..."
   LANGFUSE_SECRET_KEY = "sk-lf-..."
   LANGFUSE_HOST = "https://cloud.langfuse.com"
   ```
5. Deploy. Every push to `main` redeploys. Put the app's URL at the top of this README.

Streamlit Cloud's disk doesn't persist. The event log resets on restart, so Langfuse is the production record. Commit the corpus file so BM25 works there, or use Qdrant Cloud for vector search.

## Going live with real models and Langfuse

1. Set a hard monthly spend limit on the OpenAI key.
2. Create a Langfuse Cloud project, or self-host it ([docker-compose.langfuse.md](docker-compose.langfuse.md)), and put the keys in `.env`.
3. Add 15 to 20 open-access arXiv papers as `data/papers/P01.pdf`…, list them in `data/papers.csv`, run `make ingest`, and set `CITESURE_CORPUS`.
4. Do the error analysis (`docs/error_analysis.md`), then rewrite and review the golden set against the real papers. Run `make upload-golden`.
5. Label judge examples and run `make calibrate`. Don't trust the judge until the held-out numbers are good.
6. Add the GitHub secrets, protect `main` so the `evals / gate` check is required, and open a "simplify the prompt" PR to see the gate go red.
7. In Langfuse, add an LLM-as-a-judge rule on 20% of `app_version:v2` traces, build the dashboard and set up the weekly annotation queue.

The full checklist is in [docs/GOING_LIVE.md](docs/GOING_LIVE.md).

## Honest notes and limits

- The bundled corpus is six short "(sample)" papers, and the 25 seed cases (marked `reviewed_by: seed-example`) are placeholders so everything runs on day one. Replace them with real papers and your own reviewed cases.
- Demo mode uses a stub generator and a word-overlap judge. Its scores show how the system behaves, not how a real model performs.
- Live mode is written against the current OpenAI and Langfuse Python SDKs, but it hasn't been run with real keys yet.
- In demo mode, latency and cost are near zero. They become meaningful in live mode.
- No licence file is included yet. Add one before making the repo public (the project plan suggests MIT).

## What's next

- Evaluate multi-step agent runs like a literature review: plan quality, each tool call and the final synthesis, scored separately.
- A pairwise judge (v1 vs v2 side by side, order swapped) for cases where both pass the bars.
- Consistency checks: the same question in three phrasings must agree on facts and citations.
- Cost per answer per version as a gate input, not just a chart.
