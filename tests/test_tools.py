"""Tools and tool evals."""

from app.graph import answer
from app.tools import call_tool
from evals import tool_checks


def test_calculator_is_safe_and_correct():
    assert call_tool("calculator", {"expression": "0.88 - 0.71"}).result["result"] == 0.17
    bad = call_tool("calculator", {"expression": "__import__('os').system('ls')"})
    assert not bad.ok


def test_invalid_arguments_are_caught_before_running():
    call = call_tool("get_chunk", {"chunk_id": "chunk twelve"})
    assert not call.args_valid and not call.ok


def test_unknown_chunk_is_a_tool_failure():
    call = call_tool("get_chunk", {"chunk_id": "P09:c01"})
    assert call.args_valid and not call.ok


def test_v2_uses_calculator_and_uses_its_result():
    run = answer("By how much did recall at 6 improve with section-aware chunking?", version="v2", record=False)
    assert [c.name for c in run.tool_calls] == ["search_papers", "calculator"]
    assert "0.17" in run.answer
    checks = tool_checks.all_tool_checks(run.tool_calls, run.answer, run.abstained,
                                         expected=["search_papers", "calculator"], max_calls=2,
                                         expected_results={"calculator": {"result": 0.17}})
    assert all(c.passed for c in checks.values()), {k: c.reason for k, c in checks.items()}


def test_tool_evals_catch_v1_waste():
    run = answer("By how much did recall at 6 improve with section-aware chunking?", version="v1", record=False)
    checks = tool_checks.all_tool_checks(run.tool_calls, run.answer, run.abstained,
                                         expected=["search_papers", "calculator"], max_calls=2)
    assert not checks["tool_selection"].passed  # never used the calculator
    assert not checks["tool_efficiency"].passed  # listed the library for no reason


def test_repeated_call_is_inefficient():
    calls = [call_tool("list_papers", {}), call_tool("list_papers", {})]
    assert not tool_checks.tool_efficiency(calls).passed
