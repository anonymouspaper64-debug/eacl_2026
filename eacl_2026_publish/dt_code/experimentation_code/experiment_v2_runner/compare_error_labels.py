#!/usr/bin/env python3
"""Compute v2 error-identification metrics for all completed pipelines."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
INPUT_DIR = HERE / "outputs" / "error_labels"
REPORT = HERE / "outputs" / "error_label_comparison.json"
LABELS = ("wrong_arity", "antecedent_mismatch", "wrong_rule", "correct")


def safe_divide(a: int, b: int) -> float:
    return a / b if b else 0.0


def evaluate(rows: list[dict]) -> dict:
    if len(rows) != 600 or len({row["uid"] for row in rows}) != 600:
        raise ValueError("Each pipeline must contain exactly 600 unique UIDs")
    confusion = {gold: {pred: 0 for pred in LABELS} for gold in LABELS}
    for row in rows:
        if row["gold_label"] not in LABELS or row["predicted_label"] not in LABELS:
            raise ValueError(f"Invalid label in {row['uid']}")
        confusion[row["gold_label"]][row["predicted_label"]] += 1
    per_label = {}
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[gold][label] for gold in LABELS if gold != label)
        fn = sum(confusion[label][pred] for pred in LABELS if pred != label)
        precision = safe_divide(tp, tp + fp)
        recall = safe_divide(tp, tp + fn)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": safe_divide(2 * precision * recall, precision + recall),
            "support": sum(confusion[label].values()),
        }
    accuracy = sum(confusion[label][label] for label in LABELS) / 600
    macro_f1 = sum(per_label[label]["f1"] for label in LABELS) / len(LABELS)
    weighted_f1 = sum(
        per_label[label]["f1"] * per_label[label]["support"] for label in LABELS
    ) / 600
    return {
        "n": 600,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "gold_distribution": dict(Counter(row["gold_label"] for row in rows)),
        "prediction_distribution": dict(
            Counter(row["predicted_label"] for row in rows)
        ),
        "per_label": per_label,
        "confusion_matrix": confusion,
    }


def main() -> None:
    results = {}
    uid_sets = {}
    for pipeline in ("prompt_only", "finetuned", "symbolic"):
        path = INPUT_DIR / f"{pipeline}.json"
        if not path.exists():
            print(f"Skipping incomplete pipeline: {pipeline}")
            continue
        rows = json.loads(path.read_text())
        results[pipeline] = evaluate(rows)
        uid_sets[pipeline] = {row["uid"] for row in rows}
    if len(uid_sets) > 1 and len({frozenset(uids) for uids in uid_sets.values()}) != 1:
        raise ValueError("Pipelines do not contain identical UID sets")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(results, indent=2) + "\n")
    for pipeline, metrics in results.items():
        print(
            f"{pipeline}: accuracy={metrics['accuracy']:.1%} "
            f"macro-F1={metrics['macro_f1']:.1%}"
        )
        for label, values in metrics["per_label"].items():
            print(
                f"  {label}: P={values['precision']:.1%} "
                f"R={values['recall']:.1%} F1={values['f1']:.1%}"
            )
    print(f"Saved comparison to {REPORT}")


if __name__ == "__main__":
    main()
