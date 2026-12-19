"""Validate data/golden.jsonl. Exit 1 on any error (used in CI and `make validate`)."""

import sys

from evals.golden_quality import health, validate


def main() -> int:
    cases, issues = validate()
    errors = [i for i in issues if i.severity == "error"]
    for i in issues:
        print(f"[{i.severity.upper():7}] {i.case_id:<12} {i.check:<20} {i.message}")
    print(f"\n{len(cases)} cases, {len(errors)} error(s), {len(issues) - len(errors)} warning(s)")
    print("health:", health(cases))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
