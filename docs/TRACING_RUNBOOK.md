# When an answer is wrong: the runbook

1. **Find the run.** Every answer shows a run id and, with Langfuse on, a
   trace link. On **Trace a run**, filter by guardrail failed, thumbs-down,
   abstained or run failed, or search the question text.
2. **Read the steps.** The Steps tab shows plan, act, generate and check with
   inputs and outputs. The Tool calls tab shows every call, its arguments,
   result and the planner's reason. Retrieved chunks shows what the model saw
   and in what order. The Event timeline shows timestamps for each event.
3. **Diagnose.** Press Diagnose. Add the gold chunk ids if you know them, and
   the tools the question needed. The page runs every check and judge and says
   whose fault it is:
   - **tool use**: wrong tool, bad arguments, failed call, ignored result or
     wasted calls → planner prompt (`app/prompts/tools_v2.txt`), tool schema
     or planner rules (`app/planner.py`).
   - **retrieval**: the gold chunk never reached the model → chunking, top k,
     embeddings, reranker (`app/ingest.py`, `app/retriever.py`).
   - **generation**: the evidence was there but the answer misused it →
     answer prompt (`app/prompts/v2.txt`) or model.
4. **In Langfuse** (live): open the trace; the `agent` root has `plan`, `act`
   (with a `tool` child per call), `generate` and `check` spans. Failed tools
   are marked ERROR. Scores on the trace: `guardrail.*` and `user_feedback`.
5. **Make it a test.** Save it as a candidate on the Trace page, write the
   expected answer and gold chunks, `make promote`.
6. **Fix, prove, ship.** Change the code or prompt, `make eval` locally, open a
   PR. CI must go green on the smoke split (which now includes the new case
   if you flag it `smoke`), then merge.

If the whole run crashed, the Trace page shows the `run.failed` event with the
exception, and the Langfuse trace is marked ERROR.
