"""Upload data/golden.jsonl to the Langfuse dataset `citesure-golden`.

Item ids are the stable case ids, so re-running updates items instead of
duplicating them. Every item carries the dataset version in its metadata.
"""

from __future__ import annotations

from app.config import get_settings
from evals.runner import dataset_version, load_golden

DATASET = "citesure-golden"


def main() -> None:
    if not get_settings().langfuse_enabled:
        raise SystemExit("Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_HOST first.")
    from langfuse import get_client

    lf = get_client()
    version = dataset_version()
    try:
        lf.create_dataset(name=DATASET, description="CiteSure golden set", metadata={"version": version})
    except Exception:
        pass  # already exists
    cases = load_golden()
    for c in cases:
        lf.create_dataset_item(
            dataset_name=DATASET, id=c.id,
            input={"question": c.question, "turns": c.turns},
            expected_output={"answer": c.expected_answer, "facts": c.expected_facts, "gold_chunk_ids": c.gold_chunk_ids,
                             "should_abstain": c.should_abstain, "expected_behaviour": c.expected_behaviour},
            metadata={"tags": c.tags.model_dump(), "split": c.split, "smoke": c.smoke, "source": c.source,
                      "added_in": c.added_in, "dataset_version": version},
        )
    lf.flush()
    print(f"Uploaded {len(cases)} items to {DATASET} ({version}).")


if __name__ == "__main__":
    main()
