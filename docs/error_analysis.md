# Error analysis

Fill this in before writing any metric (checklist T16 to T19). Run 30+ varied
questions through v1, read every trace, and note the first thing that went
wrong.

## Trace notes

| # | Run id / trace | Question | First thing that went wrong |
|---|---|---|---|
| 1 | | | |

## Failure modes (grouped, with counts)

| Failure mode | Count | Checked by |
|---|---|---|
| Uncited claim | | citation_format |
| Cites the wrong chunk | | citation_support judge |
| Answers an unanswerable question | | abstention |
| Number not in source | | number_fidelity |
| Evidence never retrieved | | recall_at_k |
| Wrong or wasted tool call | | tool_selection, tool_efficiency |
| Tool result ignored | | tool_result_used |
