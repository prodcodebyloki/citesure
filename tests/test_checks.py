"""Unit tests for the code checks, the event log and the pipeline wiring."""

from app import events
from app.graph import answer
from evals import checks


def test_citation_format_flags_uncited_sentence():
    r = checks.citation_format("Recall rose to 0.88 [P01:c03]. It is the best method.", abstained=False)
    assert not r.passed and "uncited" in r.reason


def test_citation_format_accepts_abstention():
    assert checks.citation_format("The papers in the library don't say.", abstained=True).passed


def test_citation_exists_catches_fabricated_source():
    r = checks.citation_exists("A claim [P09:c01].", retrieved_ids=["P01:c03"])
    assert not r.passed and "P09:c01" in r.reason


def test_number_fidelity():
    text = {"P01:c03": "recall at 6 rose from 0.71 to 0.88"}
    assert checks.number_fidelity("Recall reached 0.88 [P01:c03].", text).passed
    assert not checks.number_fidelity("Recall reached 0.93 [P01:c03].", text).passed


def test_recall_and_mrr():
    assert checks.recall_at_k(["P01:c01", "P01:c03"], ["P01:c03"]).passed
    assert checks.mrr(["P01:c01", "P01:c03"], ["P01:c03"]) == 0.5


def test_drop_unretrieved_citations():
    cleaned, dropped = checks.drop_unretrieved_citations("A [P01:c03]. B [P09:c01].", ["P01:c03"])
    assert dropped == ["P09:c01"] and "[P09:c01]" not in cleaned


def test_run_emits_events_and_steps():
    run = answer("What recall at 6 did section-aware chunking reach?", version="v2")
    assert [s.name for s in run.steps] == ["plan", "act", "plan", "generate", "check"]
    types = [e["type"] for e in events.events_for_run(run.run_id)]
    assert types[0] == "run.started" and types[-1] == "run.completed"
    assert {"plan.completed", "act.completed", "tool.called", "generate.completed", "check.completed"} <= set(types)


def test_v2_abstains_on_unanswerable():
    run = answer("Which GPU cluster was used to train the reranker?", version="v2", record=False)
    assert run.abstained
