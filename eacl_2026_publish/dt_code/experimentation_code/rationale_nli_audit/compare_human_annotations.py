#!/usr/bin/env python3
"""Compare two independent multi-label rationale annotation files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from config import LABELS


ANNOTATION_COLUMNS = tuple(f"expresses_{label}" for label in LABELS) + (
    "no_clear_diagnosis",
)


def parse_binary(value: str) -> int:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "x"}:
        return 1
    if normalized in {"0", "false", "no", "n", ""}:
        return 0
    raise ValueError(f"Expected a binary annotation, received {value!r}")


def load_annotations(path: Path) -> dict[str, dict[str, int]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"item_id", *ANNOTATION_COLUMNS}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        annotations: dict[str, dict[str, int]] = {}
        for row_number, row in enumerate(reader, start=2):
            item_id = str(row["item_id"]).strip()
            if not item_id:
                raise ValueError(f"{path}:{row_number} has an empty item_id")
            if item_id in annotations:
                raise ValueError(f"{path} contains duplicate item_id {item_id!r}")
            annotations[item_id] = {
                column: parse_binary(row[column]) for column in ANNOTATION_COLUMNS
            }
    return annotations


def cohens_kappa(left: list[int], right: list[int]) -> float | None:
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_positive = sum(left) / len(left)
    right_positive = sum(right) / len(right)
    expected = (
        left_positive * right_positive
        + (1.0 - left_positive) * (1.0 - right_positive)
    )
    return None if expected == 1.0 else (observed - expected) / (1.0 - expected)


def selected_set(row: dict[str, int]) -> frozenset[str]:
    return frozenset(column for column, selected in row.items() if selected)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute agreement between two blinded rationale annotators."
    )
    parser.add_argument("--annotator-a", required=True, type=Path)
    parser.add_argument("--annotator-b", required=True, type=Path)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).parent / "outputs" / "human_agreement.json",
    )
    parser.add_argument(
        "--disagreements",
        type=Path,
        default=Path(__file__).parent / "outputs" / "human_disagreements.csv",
    )
    args = parser.parse_args()

    left = load_annotations(args.annotator_a)
    right = load_annotations(args.annotator_b)
    if not left:
        raise ValueError("Annotation files contain no items")
    if set(left) != set(right):
        missing_from_a = sorted(set(right).difference(left))
        missing_from_b = sorted(set(left).difference(right))
        raise ValueError(
            "The files must contain identical item_id values. "
            f"Missing from A: {missing_from_a[:10]}; "
            f"missing from B: {missing_from_b[:10]}"
        )

    item_ids = sorted(left)
    per_column: dict[str, dict[str, float | None]] = {}
    for column in ANNOTATION_COLUMNS:
        values_a = [left[item_id][column] for item_id in item_ids]
        values_b = [right[item_id][column] for item_id in item_ids]
        per_column[column] = {
            "raw_agreement": sum(a == b for a, b in zip(values_a, values_b))
            / len(item_ids),
            "cohens_kappa": cohens_kappa(values_a, values_b),
            "annotator_a_positive_rate": sum(values_a) / len(item_ids),
            "annotator_b_positive_rate": sum(values_b) / len(item_ids),
        }

    disagreeing_ids = [
        item_id
        for item_id in item_ids
        if selected_set(left[item_id]) != selected_set(right[item_id])
    ]
    report = {
        "n_items": len(item_ids),
        "exact_annotation_set_agreement": 1.0
        - (len(disagreeing_ids) / len(item_ids)),
        "n_disagreements": len(disagreeing_ids),
        "per_binary_category": per_column,
        "note": (
            "Cohen's kappa is reported separately for each binary category. "
            "A null kappa means chance correction is undefined because both "
            "annotators used only one value."
        ),
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    args.disagreements.parent.mkdir(parents=True, exist_ok=True)
    with args.disagreements.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["item_id", "annotator_a_labels", "annotator_b_labels"],
        )
        writer.writeheader()
        for item_id in disagreeing_ids:
            writer.writerow(
                {
                    "item_id": item_id,
                    "annotator_a_labels": "|".join(sorted(selected_set(left[item_id]))),
                    "annotator_b_labels": "|".join(sorted(selected_set(right[item_id]))),
                }
            )

    print(json.dumps(report, indent=2))
    print(f"Saved report to {args.report}")
    print(f"Saved disagreements to {args.disagreements}")


if __name__ == "__main__":
    main()
