# Going live

## 1. Keys and spend caps
- OpenAI key with a hard monthly spend limit set in the OpenAI dashboard.
- Langfuse Cloud project (Hobby is free): public key, secret key, host.

## 2. Real papers
- 15 to 20 open-access arXiv papers on one theme; record ids, titles and
  licences in `data/papers.csv`; save PDFs as `data/papers/P01.pdf`…
- `make ingest`, then set `CITESURE_CORPUS=data/corpus_v2.jsonl`.
- Rewrite the golden set against the real papers (`docs/GOLDEN_DATASET.md`).

## 3. CI gate
- Push the repo to GitHub. Add repository secrets `OPENAI_API_KEY`,
  `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`.
- Settings → Branches → protect `main`, require the `evals / gate` check.
- Open a PR that deletes the cite-every-claim rule from `app/prompts/v2.txt`
  and confirm it goes red. That is the demo moment.

## 4. Deploy the app (Streamlit Community Cloud)
- New app → this repo → branch `main` → main file `streamlit_app.py`,
  Python 3.11.
- Secrets (TOML): `OPENAI_API_KEY`, `LANGFUSE_*`, `CITESURE_APP_VERSION = "v2"`,
  `CITESURE_ENV = "production"`. The app reads `st.secrets` as a fallback.
- Note: the Qdrant folder and event log are not permanent there. Commit the
  corpus file (BM25 works without Qdrant) or use Qdrant Cloud, and treat
  Langfuse as the production record.

## 5. Online evals in Langfuse
- LLM-as-a-judge evaluator on 20% of traces tagged `app_version:v2`, for
  faithfulness and citation support (use the prompts in `evals/prompts/`).
- The inline guardrail scores (`guardrail.*`) already arrive on every trace.
- Dashboard: pass rate per score, `user_feedback`, p95 latency and cost per
  trace, split by version tag.

## 6. Weekly loop
- Annotation queue of about 30 traces: low scores, thumbs-down, random.
- Compare your labels with the judge's (judge drift).
- `make export-failures` (or `python -m scripts.export_failures --langfuse`),
  review, `make promote`, PR.

## Rolling back
A drop on the dashboard after a deploy: revert the merge commit on `main`;
Streamlit Cloud redeploys the previous version. Prompt-only changes can also
be rolled back by switching `CITESURE_APP_VERSION`.
