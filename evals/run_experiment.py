"""Compare app versions on the golden set as an experiment.

    python -m evals.run_experiment --versions v1 v2 --split dev

With Langfuse keys set (and the dataset uploaded by `make upload-golden`), each
version runs as a Langfuse dataset experiment, so the runs appear side by side
in Langfuse's compare view with per-item scores, cost and latency. Without
keys, the same comparison runs locally and prints a table.
"""

from __future__ import annotations

import argparse

from app.config import get_settings
from evals.runner import CHECK_ORDER, load_golden, run_case, run_eval

DATASET = "citesure-golden"


def langfuse_experiment(version: str, split: str) -> None:
    from langfuse import Evaluation, get_client

    lf = get_client()
    golden = {c.id: c for c in load_golden(split=split)}
    dataset = lf.get_dataset(DATASET)
    items = [i for i in dataset.items if i.id in golden]

    def task(*, item, **kwargs):
        res = run_case(golden[item.id], version)
        return {"answer": res.answer, "checks": res.checks, "recall": res.recall, "attribution": res.attribution}

    def make_eval(name):
        def _ev(*, output, **kwargs):
            value = output["recall"] if name == "recall_at_k" else float(output["checks"][name])
            return Evaluation(name=name, value=value)
        return _ev

    result = lf.run_experiment(
        name="citesure", run_name=f"{version}-{split}", data=items, task=task,
        evaluators=[make_eval(c) for c in CHECK_ORDER],
        metadata={"app_version": version, "split": split},
    )
    print(result.format())
    lf.flush()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--versions", nargs="+", default=["v1", "v2"])
    p.add_argument("--split", default="dev")
    args = p.parse_args()
    if get_settings().langfuse_enabled:
        for v in args.versions:
            langfuse_experiment(v, args.split)
        return
    reports = [run_eval(args.split, v, record_failures=False) for v in args.versions]
    header = f"{'check':<20}" + "".join(f"{r.version:>10}" for r in reports)
    print(header + "\n" + "-" * len(header))
    for c in ["pass_all"] + CHECK_ORDER:
        vals = [r.pass_rate(None if c == "pass_all" else c) for r in reports]
        print(f"{c:<20}" + "".join(f"{v:>10.0%}" for v in vals))
    for r in reports:
        lo, hi = r.bootstrap_ci()
        print(f"{r.version}: pass_all 95% CI {lo:.0%} to {hi:.0%}; failures by cause {r.attribution_counts()}")
        r.save()


if __name__ == "__main__":
    main()
