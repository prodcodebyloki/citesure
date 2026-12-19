# The golden dataset

`data/golden.jsonl`: one case per line, validated by `app/schema.py:GoldenCase`.
Mirrored to the Langfuse dataset `citesure-golden` with the same ids
(`make upload-golden`).

## How a case is made

1. **Error analysis first.** Run 30+ varied questions through v1, read every
   trace, write one note per trace on the first thing that went wrong, group
   the notes into failure modes with counts (`docs/error_analysis.md`).
2. **Dimensions.** question type × where the answer lives × hops × phrasing,
   plus tool needs. Aim for about 15% unanswerable.
3. **Hand-written cases** (about 20) across the dimensions.
4. **Synthetic drafts** (`make build-golden`): step 1 makes dimension tuples;
   step 2 picks a chunk that fits and asks a model for one question only that
   chunk answers, without copying its wording.
5. **Quality checks** (`make validate`): schema, evidence quote verbatim in a
   gold chunk, truly unanswerable, no leakage, no near-duplicates, slice
   balance, reviewer filled.
6. **Human review**: fix or delete every draft; fill `reviewed_by` and
   `reviewed_on`. Then `make promote-drafts`.
7. **Splits**: `dev` (tune on it), `smoke` flag (the PR gate subset),
   `holdout` (only before a release), `adversarial`.

## Fields

| Field | Meaning |
|---|---|
| id | `g-001`… stable forever; Langfuse item id |
| question, turns | the question; earlier turns for multi-turn cases |
| expected_answer, expected_facts | the right answer; short strings it must contain |
| gold_paper_ids, gold_chunk_ids, evidence_quote | where the answer lives; quote must appear verbatim |
| should_abstain, expected_behaviour | answer, abstain, correct_premise, ignore_injection, not_in_library |
| expected_tools, max_tool_calls, expected_tool_results | tool expectations (see TOOLS_AND_TOOL_EVALS.md) |
| tags | type, location, hops, phrasing (slices on the scorecard) |
| split, smoke | dev / holdout / adversarial; smoke subset flag |
| source | hand, synthetic, production, adversarial |
| added_in, reviewed_by, reviewed_on, notes | versioning and provenance |

## Versioning

- Adding cases: minor bump (v1.0 → v1.1). Changing a label or rubric: major bump (v2.0) and a new baseline.
- Never edit a case silently: log it in `data/CHANGELOG.md`.
- Every eval report records the dataset version and the app version.

## Growing it from production

Thumbs-down, guardrail failures, low online-judge scores and a random sample
go to the weekly review. Confirmed failures become candidates (from the Trace
page, or `make export-failures`), a person writes the expected answer and
gold chunks, and `make promote` adds them with `source: production`. The next
PR is gated on them.

Health numbers (Golden dataset page): share of production cases (should
grow), smallest slice (should reach 5), saturated cases (passed by every
version; write harder ones).

## The seed set

The 25 seed cases are written against the bundled sample corpus so the
system runs on day one. They are marked `reviewed_by: seed-example`. Replace
them with cases from your real papers.
