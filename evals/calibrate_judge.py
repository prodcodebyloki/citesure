"""Measure the citation-support judge against human labels before trusting it.

    python -m evals.calibrate_judge                 # report on dev and holdout labels

Reports the true positive rate (share of real failures the judge catches) and
the true negative rate (share of good sentences it passes), plus the confusion
matrix, and writes them to runs/judge_calibration.json for the README.
Tune the judge prompt on the dev labels; report the holdout numbers. If
holdout drops well below dev, the prompt is overfit.

Here "positive" means FAIL, because catching failures is the judge's job.
"""

from __future__ import annotations

import json

from app.config import get_settings
from app.schema import JudgeLabel
from evals.judges import support_one


def evaluate(split: str) -> dict:
    s = get_settings()
    labels = [JudgeLabel(**json.loads(x)) for x in s.judge_labels_path.read_text().splitlines() if x.strip()]
    labels = [lab for lab in labels if lab.split == split]
    tp = fn = tn = fp = 0
    rows = []
    for lab in labels:
        verdict, _ = support_one(lab.sentence, lab.chunk_text, s)
        judge_fail, human_fail = verdict == "FAIL", lab.human_label == "fail"
        tp += judge_fail and human_fail
        fn += (not judge_fail) and human_fail
        tn += (not judge_fail) and (not human_fail)
        fp += judge_fail and (not human_fail)
        rows.append({"id": lab.id, "human": lab.human_label, "judge": verdict.lower()})
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    return {"split": split, "n": len(labels), "tpr": tpr, "tnr": tnr,
            "confusion": {"judge_fail_human_fail": tp, "judge_pass_human_fail": fn,
                          "judge_pass_human_pass": tn, "judge_fail_human_pass": fp},
            "method": f"llm:{s.judge_model}" if s.live else "heuristic", "rows": rows}


def main() -> None:
    out = {}
    for split in ("dev", "holdout"):
        r = evaluate(split)
        out[split] = r
        f = lambda x: "n/a" if x is None else f"{x:.0%}"  # noqa: E731
        print(f"{split:8} n={r['n']:<3} TPR {f(r['tpr'])}  TNR {f(r['tnr'])}  ({r['method']})")
        c = r["confusion"]
        print(f"          human FAIL: judge FAIL {c['judge_fail_human_fail']}, judge PASS {c['judge_pass_human_fail']}")
        print(f"          human PASS: judge PASS {c['judge_pass_human_pass']}, judge FAIL {c['judge_fail_human_pass']}")
    path = get_settings().runs_dir / "judge_calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print("saved", path)


if __name__ == "__main__":
    main()
