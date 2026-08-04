#!/usr/bin/env python3
"""Compare the 2 models × 3 prompt ablation conditions."""

import json
from pathlib import Path

from compare_error_labels import evaluate

HERE = Path(__file__).resolve().parent
INPUT = HERE / "outputs" / "error_labels"
OUTPUT = HERE / "outputs" / "prompt_ablation_comparison.json"
results = {}
for pipeline in ("prompt_only", "finetuned"):
    for variant in ("current", "original", "clarified"):
        name = f"{pipeline}__{variant}"
        path = INPUT / f"{name}.json"
        if not path.exists():
            continue
        rows = json.loads(path.read_text())
        # evaluate() expects 600; repeat-free ablations need the same math at n=80.
        if len(rows) != 80:
            raise ValueError(f"{name} has {len(rows)} rows; expected 80")
        confusion = {
            gold: {pred: 0 for pred in ("wrong_arity", "antecedent_mismatch", "wrong_rule", "correct")}
            for gold in ("wrong_arity", "antecedent_mismatch", "wrong_rule", "correct")
        }
        for row in rows:
            confusion[row["gold_label"]][row["predicted_label"]] += 1
        per_label = {}
        for label in confusion:
            tp = confusion[label][label]
            fp = sum(confusion[g][label] for g in confusion if g != label)
            fn = sum(confusion[label][p] for p in confusion[label] if p != label)
            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            per_label[label] = {"precision": precision, "recall": recall, "f1": f1}
        results[name] = {
            "accuracy": sum(confusion[x][x] for x in confusion) / 80,
            "macro_f1": sum(x["f1"] for x in per_label.values()) / 4,
            "per_label": per_label,
            "confusion_matrix": confusion,
        }
OUTPUT.write_text(json.dumps(results, indent=2) + "\n")
for name, metrics in results.items():
    antecedent = metrics["per_label"]["antecedent_mismatch"]
    print(
        f"{name}: accuracy={metrics['accuracy']:.1%} macro-F1={metrics['macro_f1']:.1%} "
        f"antecedent P/R/F1={antecedent['precision']:.1%}/"
        f"{antecedent['recall']:.1%}/{antecedent['f1']:.1%}"
    )
print(f"Saved {OUTPUT}")
