# Tools and tool evals

## The tools (app/tools.py)

| Tool | Arguments | Returns | Use it when |
|---|---|---|---|
| `search_papers` | query, top_k (1 to 20) | ranked chunks | almost always: it is how evidence is found |
| `get_chunk` | chunk_id like `P02:c03` | one chunk | the question names a chunk |
| `list_papers` | none | ids, titles, abstract chunk ids | the question is about what the library holds |
| `calculator` | expression (numbers and + - * / only) | result | the question asks for a change, difference or ratio |

Every call is validated against its pydantic argument model before it runs.
Bad arguments, unknown tools and errors are recorded on the `ToolCall`
instead of crashing the run.

## The tool checks (evals/tool_checks.py)

| Check | Failure it catches | Offline (golden case) | Inline (live traffic) | Bar |
|---|---|---|---|---|
| tool_selection | missing or wrong tool | `expected_tools` all called | no (needs expectations) | 95% |
| tool_args | invalid arguments, wrong values fed in | args valid and `expected_tool_results` match | args valid | 100% |
| tool_success | broken tool, bad id | no errors | no errors | 98% |
| tool_result_used | called and ignored | every result appears in the answer | same | 90% |
| tool_efficiency | wasted latency and cost | no unneeded tool, no repeat, ≤ `max_tool_calls` | no repeat, ≤ 4 calls | 90% |

"Used" means: a search returned a chunk the answer cites; a fetched chunk is
cited; a listed paper is named; a calculator result appears as a number.

## Golden cases for tools

Every golden case carries three tool fields:

```json
"expected_tools": ["search_papers", "calculator"],
"max_tool_calls": 2,
"expected_tool_results": {"calculator": {"result": 0.17}}
```

The seed set has tool cases of each kind: calculation (difference between two
reported results), library lookup (which papers, is there a paper on X, one
that is not in the library), and chunk lookup by id. When you write your own,
keep about 1 in 5 cases tool-heavy and include at least one case where the
right move is to call fewer tools.

## How v1 and v2 differ

v1's planner lists the library before every question (unneeded), searches
only the top 3 and never uses the calculator. The tool checks catch all
three: `tool_efficiency` (unneeded list_papers), `tool_result_used` (catalogue
ignored), `tool_selection` (no calculator on calculation questions).

## Where to see them

- **Ask CiteSure**: a table of tool calls under each answer, with tool badges.
- **Trace a run**: the Tool calls tab with arguments, results and why the planner chose each; Diagnose runs the selection check once you say which tools were needed.
- **Langfuse**: each call is a `tool` observation inside the `act` span, marked ERROR when it fails, and the inline tool scores are attached to the trace.
- **Go live and monitor**: calls, success rate and p95 time per tool.
