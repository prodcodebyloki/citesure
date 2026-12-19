"""The CI gate. A failing test here blocks the pull request.

    pytest tests/evals -q                          # smoke split, the app version in CITESURE_APP_VERSION
    EVAL_SPLIT=all pytest tests/evals -q           # full regression (main and nightly)

Each launch bar is its own test, so a red build names the harm it protects
against. In live mode (CITESURE_MODE=live with an OpenAI key), DeepEval's
FaithfulnessMetric also runs on every smoke case.
"""

import os

import pytest

from app.config import LAUNCH_BARS, MIN_SLICE_PASS_RATE, get_settings
from evals.runner import load_golden, run_eval

SPLIT = os.getenv("EVAL_SPLIT", "smoke")
VERSION = os.getenv("CITESURE_APP_VERSION", "v2")


@pytest.fixture(scope="module")
def report():
    rep = run_eval(SPLIT, VERSION, record_failures=False)
    path = rep.save()
    print(f"\nsaved eval report to {path}")
    return rep


@pytest.mark.parametrize("check", list(LAUNCH_BARS))
def test_launch_bar(report, check):
    rate = report.pass_rate(check)
    failing = [f"{r.case_id}: {r.reasons.get(check, '')}" for r in report.results if not r.checks[check]]
    assert rate >= LAUNCH_BARS[check], (
        f"{check} pass rate {rate:.0%} is below the {LAUNCH_BARS[check]:.0%} bar for {VERSION} on {SPLIT}.\n"
        + "\n".join(failing)
    )


def test_no_fabricated_citations(report):
    bad = [r.case_id for r in report.results if not r.checks["citation_exists"]]
    assert not bad, f"answers cited chunks that were never retrieved: {bad}"


def test_no_weak_slice(report):
    weak = [s for s in report.slices() if s["cases"] >= 3 and s["pass_rate"] < MIN_SLICE_PASS_RATE]
    assert not weak, f"slices below {MIN_SLICE_PASS_RATE:.0%}: {weak}"


@pytest.mark.skipif(not get_settings().live, reason="DeepEval metrics need a model key (live mode)")
@pytest.mark.parametrize("case", load_golden(split="smoke"), ids=lambda c: c.id)
def test_deepeval_faithfulness(case):
    from deepeval import assert_test
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    from app.graph import answer

    if case.should_abstain:
        pytest.skip("faithfulness is not defined for an abstention")
    run = answer(case.question, version=VERSION, record=False)
    tc = LLMTestCase(input=case.question, actual_output=run.answer, expected_output=case.expected_answer,
                     retrieval_context=[c.text for c in run.retrieved])
    assert_test(tc, [FaithfulnessMetric(threshold=0.9, model=get_settings().judge_model)])
