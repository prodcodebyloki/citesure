# GitHub "About" box for this repo

These show on the repo card, in search results and on your profile. They are
applied with the commands below once the repo exists on GitHub (or by hand:
the gear icon next to "About" on the repo page).

**Description** (under 350 characters):

> Eval-first research-paper agent: cites a source after every claim, uses tools (search, chunk lookup, calculator), traced in Langfuse, tested on a versioned golden dataset, gated in CI, with a Streamlit app that shows and diagnoses every step.

**Website:** the Streamlit Community Cloud URL, once deployed.

**Topics:**

`llm-evaluation` `evals` `rag` `ai-agents` `langgraph` `langfuse` `deepeval` `llm-as-a-judge` `golden-dataset` `tool-use` `streamlit` `qdrant` `openai` `python` `github-actions`

## Apply with the GitHub API

```bash
gh api -X PATCH repos/<owner>/citesure \
  -f description="Eval-first research-paper agent: cites a source after every claim, uses tools (search, chunk lookup, calculator), traced in Langfuse, tested on a versioned golden dataset, gated in CI, with a Streamlit app that shows and diagnoses every step."
gh api -X PUT repos/<owner>/citesure/topics \
  -f "names[]=llm-evaluation" -f "names[]=evals" -f "names[]=rag" -f "names[]=ai-agents" \
  -f "names[]=langgraph" -f "names[]=langfuse" -f "names[]=deepeval" -f "names[]=llm-as-a-judge" \
  -f "names[]=golden-dataset" -f "names[]=tool-use" -f "names[]=streamlit" -f "names[]=qdrant" \
  -f "names[]=openai" -f "names[]=python" -f "names[]=github-actions"
```
