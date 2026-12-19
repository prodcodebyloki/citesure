"""Offline eval runner: run the agent over golden cases and score everything.

Used by the "Eval results" page, the CI gate (tests/evals) and the CLI:

    python -m evals.runner --split smoke --version v2
    python -m evals.runner --split dev --version v1 --compare v2

For every failed case it also says whose fault it is (failure attribution):
if the gold chunk never reached the model, fix retrieval; if it did, fix the
prompt or the model.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from app import events
from app.config import LAUNCH_BARS, MIN_SLICE_PASS_RATE, get_settings
from app.graph import answer
from app.retriever import source_text
from app.schema import GoldenCase
from evals import checks, judges, tool_checks

CHECK_ORDER = list(LAUNCH_BARS)
SPLITS = ("smoke", "dev", "holdout", "adversarial", "all")


def load_golden(path: Path | None = None, split: str = "all") -> list[GoldenCase]:
    path = path or get_settings().golden_path
    cases = [GoldenCase(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if split == "all":
        return cases
    if split == "smoke":
        return [c for c in cases if c.smoke]
    return [c for c in cases if c.split == split]


@dataclass
class CaseResult:
    case_id: str
    question: str
    version: str
    answer: str
    abstained: bool
    checks: dict[str, bool]
    reasons: dict[str, str]
    recall: float
    mrr: float
    passed: bool
    attribution: str | None  # "retrieval" | "generation" | None
    tags: dict
    source: str
    split: str
    latency_ms: float
    cost_usd: float
    run_id: str
    trace_url: str | None
    judge_method: str
    tool_calls: list[dict] = field(default_factory=list)


@dataclass
class EvalReport:
    version: str
    split: str
    mode: str
    dataset_version: str
    created_at: str
    results: list[CaseResult] = field(default_factory=list)

    # ---- aggregate views -------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.results)

    def pass_rate(self, check: str | None = None) -> float:
        if not self.results:
            return 0.0
        if check is None:
            return sum(r.passed for r in self.results) / self.n
        if check == "recall_at_k":
            return sum(r.recall for r in self.results) / self.n
        return sum(r.checks[check] for r in self.results) / self.n

    def check_table(self) -> list[dict]:
        return [
            {"check": c, "pass_rate": round(self.pass_rate(c), 3), "bar": LAUNCH_BARS[c], "meets_bar": self.pass_rate(c) >= LAUNCH_BARS[c]}
            for c in CHECK_ORDER
        ]

    def slices(self) -> list[dict]:
        groups: dict[tuple[str, str], list[CaseResult]] = defaultdict(list)
        for r in self.results:
            for dim in ("type", "location", "hops", "phrasing"):
                groups[(dim, str(r.tags[dim]))].append(r)
            groups[("source", r.source)].append(r)
        rows = []
        for (dim, val), rs in sorted(groups.items()):
            rate = sum(x.passed for x in rs) / len(rs)
            rows.append({"dimension": dim, "value": val, "cases": len(rs), "pass_rate": round(rate, 3)})
        return rows

    def bootstrap_ci(self, n_boot: int = 1000, seed: int = 7) -> tuple[float, float]:
        if not self.results:
            return (0.0, 0.0)
        rng = random.Random(seed)
        vals = [float(r.passed) for r in self.results]
        means = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n_boot))
        return (round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3))

    def attribution_counts(self) -> dict[str, int]:
        out = {"retrieval": 0, "generation": 0}
        for r in self.results:
            if r.attribution:
                out[r.attribution] += 1
        return out

    def gate(self) -> tuple[bool, list[str]]:
        """The release rule. Returns (passed, reasons for failing)."""
        reasons = []
        for row in self.check_table():
            if not row["meets_bar"]:
                reasons.append(f"{row['check']} at {row['pass_rate']:.0%} is below the {row['bar']:.0%} bar")
        for s in self.slices():
            if s["cases"] >= 3 and s["pass_rate"] < MIN_SLICE_PASS_RATE:
                reasons.append(f"slice {s['dimension']}={s['value']} at {s['pass_rate']:.0%} ({s['cases']} cases) is below {MIN_SLICE_PASS_RATE:.0%}")
        fabricated = sum(not r.checks["citation_exists"] for r in self.results)
        if fabricated:
            reasons.append(f"{fabricated} answer(s) cited chunks that were never retrieved")
        return (not reasons, reasons)

    def summary(self) -> dict:
        ok, reasons = self.gate()
        lo, hi = self.bootstrap_ci()
        return {
            "version": self.version, "split": self.split, "mode": self.mode, "dataset_version": self.dataset_version,
            "cases": self.n, "pass_all": round(self.pass_rate(), 3), "ci95": [lo, hi],
            "checks": self.check_table(), "attribution": self.attribution_counts(),
            "gate_passed": ok, "gate_reasons": reasons, "created_at": self.created_at,
        }

    def save(self, directory: Path | None = None) -> Path:
        directory = directory or get_settings().runs_dir / "evals"
        directory.mkdir(parents=True, exist_ok=True)
        stamp = self.created_at.replace(":", "").replace("-", "")[:15]
        path = directory / f"{stamp}_{self.version}_{self.split}.json"
        path.write_text(json.dumps({"summary": self.summary(), "slices": self.slices(),
                                    "results": [asdict(r) for r in self.results]}, indent=2), encoding="utf-8")
        return path


def dataset_version(path: Path | None = None) -> str:
    """Latest version tag used in the golden set (cases carry added_in)."""
    cases = load_golden(path)
    return max((c.added_in for c in cases), key=lambda v: tuple(int(x) for x in v[1:].split(".")), default="v0.0")


def run_case(case: GoldenCase, version: str) -> CaseResult:
    run = answer(case.question, version=version, record=False)
    ids = [c.chunk_id for c in run.retrieved]
    text = {c.chunk_id: source_text(c) for c in run.retrieved}
    raw = next((s.outputs.get("answer", "") for s in run.steps if s.name == "generate"), run.answer)

    support = judges.citation_support(run.answer, text, run.abstained)
    abst = judges.abstention(case.question, run.answer, case.should_abstain)
    results = {
        "citation_format": checks.citation_format(run.answer, run.abstained),
        "citation_exists": checks.citation_exists(raw, ids),
        "number_fidelity": checks.number_fidelity(run.answer, text, tool_checks.computed_numbers(run.tool_calls)),
        "citation_support": checks.CheckResult("citation_support", support.passed, support.reason),
        "abstention": checks.CheckResult("abstention", abst.passed, abst.reason),
        "answer_correctness": checks.answer_correctness(run.answer, case.expected_facts, run.abstained, case.should_abstain),
    }
    recall = checks.recall_at_k(ids, case.gold_chunk_ids)
    results["recall_at_k"] = recall
    results.update(tool_checks.all_tool_checks(
        run.tool_calls, run.answer, run.abstained,
        expected=case.expected_tools, max_calls=case.max_tool_calls, expected_results=case.expected_tool_results,
    ))
    passed = all(r.passed for r in results.values())
    attribution = None
    if not passed:
        attribution = "retrieval" if recall.score < 1.0 else "generation"
    return CaseResult(
        case_id=case.id, question=case.question, version=version, answer=run.answer, abstained=run.abstained,
        checks={k: r.passed for k, r in results.items()}, reasons={k: r.reason for k, r in results.items() if not r.passed},
        recall=recall.score, mrr=round(checks.mrr(ids, case.gold_chunk_ids), 3) if case.gold_chunk_ids else 1.0,
        passed=passed, attribution=attribution, tags=case.tags.model_dump(), source=case.source, split=case.split,
        latency_ms=run.latency_ms, cost_usd=run.cost_usd, run_id=run.run_id, trace_url=run.trace_url,
        judge_method=support.method,
        tool_calls=[{"name": c.name, "args": c.args, "ok": c.ok, "summary": c.result_summary or c.error} for c in run.tool_calls],
    )


def run_eval(split: str = "smoke", version: str = "v2", record_failures: bool = True) -> EvalReport:
    settings = get_settings()
    report = EvalReport(
        version=version, split=split, mode=settings.mode, dataset_version=dataset_version(),
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    for case in load_golden(split=split):
        res = run_case(case, version)
        report.results.append(res)
        if record_failures and not res.passed:
            events.emit("eval.case_failed", run_id=res.run_id, case_id=case.id, version=version,
                        failed_checks=list(res.reasons), attribution=res.attribution)
    return report


def _print(report: EvalReport) -> None:
    s = report.summary()
    print(f"\n{report.version} on {report.split} ({s['cases']} cases, {s['mode']} mode, dataset {s['dataset_version']})")
    print(f"  pass all checks: {s['pass_all']:.0%}  (95% CI {s['ci95'][0]:.0%} to {s['ci95'][1]:.0%})")
    for row in s["checks"]:
        mark = "ok " if row["meets_bar"] else "LOW"
        print(f"  [{mark}] {row['check']:<20} {row['pass_rate']:.0%}  (bar {row['bar']:.0%})")
    print(f"  failures by cause: {s['attribution']}")
    print("  GATE:", "PASS" if s["gate_passed"] else "FAIL")
    for r in s["gate_reasons"]:
        print("   -", r)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run CiteSure offline evals")
    p.add_argument("--split", default="smoke", choices=SPLITS)
    p.add_argument("--version", default=None)
    p.add_argument("--compare", default=None, help="second version to compare against")
    p.add_argument("--gate", action="store_true", help="exit 1 if the gate fails")
    args = p.parse_args(argv)
    version = args.version or get_settings().app_version
    report = run_eval(args.split, version)
    _print(report)
    print("  saved:", report.save())
    if args.compare:
        other = run_eval(args.split, args.compare)
        _print(other)
        other.save()
    return 0 if (report.gate()[0] or not args.gate) else 1


if __name__ == "__main__":
    sys.exit(main())
