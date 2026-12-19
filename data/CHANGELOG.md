# Golden dataset changelog

Every change to data/golden.jsonl is logged here with its reason. Never edit
a case silently.

- Adding cases: minor bump (v1.0 -> v1.1). Old scores stay comparable on old cases.
- Changing a label, expected answer or rubric: major bump (v2.0). Re-run the baseline.

## v1.0 (2026-12-19)
- Seed set of 25 cases for the bundled sample corpus (18 dev, 13 of them in the smoke subset; 4 holdout; 3 adversarial),
  including 9 tool-use cases (calculator, library lookup, chunk lookup).
  These exist so the pipeline runs end to end on day one. Replace them with cases written against your real papers
  (checklist tasks T20 to T28), and set reviewed_by to the person who reviewed each case.
