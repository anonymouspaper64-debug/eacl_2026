"""Create a blinded, stratified CSV for human rationale annotation."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from config import AUDIT_VERSION, LABELS, OUTPUT_DIR, PIPELINES, normalize_label


ANNOTATION_COLUMNS = [
    "expresses_wrong_arity",
    "expresses_antecedent_mismatch",
    "expresses_wrong_rule",
    "expresses_correct",
    "no_clear_diagnosis",
    "notes",
]


def load_records(path: Path) -> list[dict]:
    with path.open() as f:
        data = json.load(f)
    return data if isinstance(data, list) else data["results"]


def anonymized_id(pipeline: str, uid: str) -> str:
    digest = hashlib.sha256(f"{AUDIT_VERSION}:{pipeline}:{uid}".encode()).hexdigest()
    return digest[:16]


def allocate(total: int, cells: list[tuple[str, str]]) -> dict:
    base, remainder = divmod(total, len(cells))
    return {
        cell: base + (index < remainder)
        for index, cell in enumerate(cells)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "human_rationale_sample.csv"),
    )
    parser.add_argument(
        "--key-output",
        default=str(OUTPUT_DIR / "human_rationale_sample_key.json"),
        help="Private mapping containing pipeline, UID, predicted label, and gold",
    )
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")

    rng = random.Random(args.seed)
    pools = defaultdict(list)
    for pipeline in PIPELINES:
        for record in load_records(pipeline["path"]):
            predicted = normalize_label(record[pipeline["prediction_field"]])
            if predicted is None:
                continue
            rationale = str(record.get("hint_rationale") or "").strip()
            if not rationale:
                continue
            pools[(pipeline["name"], predicted)].append(
                {
                    "item_id": anonymized_id(pipeline["name"], record["uid"]),
                    "rationale": rationale,
                    "pipeline": pipeline["name"],
                    "uid": record["uid"],
                    "predicted_label": predicted,
                    "gold_label": normalize_label(record["label"]),
                }
            )

    cells = [
        (pipeline["name"], label)
        for pipeline in PIPELINES
        for label in LABELS
    ]
    requested = allocate(args.sample_size, cells)
    selected = []
    deficits = 0
    remaining = []
    for cell in cells:
        pool = pools[cell][:]
        rng.shuffle(pool)
        take = min(requested[cell], len(pool))
        selected.extend(pool[:take])
        remaining.extend(pool[take:])
        deficits += requested[cell] - take
    rng.shuffle(remaining)
    selected.extend(remaining[:deficits])
    rng.shuffle(selected)

    if len(selected) < args.sample_size:
        raise ValueError(
            f"Only {len(selected)} eligible items for requested {args.sample_size}"
        )

    output_path = Path(args.output)
    key_path = Path(args.key_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["item_id", "rationale", *ANNOTATION_COLUMNS],
        )
        writer.writeheader()
        for record in selected:
            writer.writerow(
                {
                    "item_id": record["item_id"],
                    "rationale": record["rationale"],
                    **{column: "" for column in ANNOTATION_COLUMNS},
                }
            )

    with key_path.open("w") as f:
        json.dump(
            {
                "audit_version": AUDIT_VERSION,
                "seed": args.seed,
                "sample_size": len(selected),
                "items": [
                    {key: value for key, value in record.items() if key != "rationale"}
                    for record in selected
                ],
            },
            f,
            indent=2,
        )
    print(f"Blinded annotations: {output_path}")
    print(f"Private key (do not give annotators): {key_path}")


if __name__ == "__main__":
    main()
