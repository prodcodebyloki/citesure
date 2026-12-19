"""The golden dataset itself must stay valid: schema, evidence, no duplicates."""

from evals.golden_quality import validate


def test_golden_has_no_blocking_errors():
    _, issues = validate()
    errors = [f"{i.case_id} {i.check}: {i.message}" for i in issues if i.severity == "error"]
    assert not errors, "\n".join(errors)
