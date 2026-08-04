"""Calibrate BART decision thresholds and evaluate on held-out human labels."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from config import AUDIT_VERSION, LABELS, OUTPUT_DIR


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_all_nli(output_dir: Path) -> list[dict]:
    records = []
    for name in ("prompt_only", "finetuned", "symbolic"):
        path = output_dir / f"{name}_nli.jsonl"
        records.extend(load_jsonl(path))
    return records


def parse_binary(value: str, column: str, item_id: str) -> int:
    value = value.strip()
    if value not in {"0", "1"}:
        raise ValueError(f"{item_id}: {column} must be 0 or 1")
    return int(value)


def load_annotations(path: Path) -> dict[str, dict]:
    annotations = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            item_id = row["item_id"].strip()
            if not item_id or item_id in annotations:
                raise ValueError(f"Missing or duplicate item_id {item_id!r}")
            labels = {
                label
                for label in LABELS
                if parse_binary(
                    row[f"expresses_{label}"],
                    f"expresses_{label}",
                    item_id,
                )
            }
            no_clear = bool(
                parse_binary(row["no_clear_diagnosis"], "no_clear_diagnosis", item_id)
            )
            if no_clear and labels:
                raise ValueError(
                    f"{item_id}: no_clear_diagnosis cannot coexist with labels"
                )
            if not no_clear and not labels:
                raise ValueError(
                    f"{item_id}: select a label or no_clear_diagnosis"
                )
            annotations[item_id] = {
                "labels": labels,
                "no_clear": no_clear,
            }
    return annotations


def load_key(path: Path) -> dict[str, dict]:
    data = json.loads(path.read_text())
    if data.get("audit_version") != AUDIT_VERSION:
        raise ValueError("Human sample key uses a different audit version")
    return {record["item_id"]: record for record in data["items"]}


def predicted_set(
    record: dict,
    threshold: float,
    margin: float,
) -> tuple[set[str], str]:
    scores = {
        label: record["nli_scores"][label]["entailment"]
        for label in LABELS
    }
    strong = {label for label, score in scores.items() if score >= threshold}
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if not strong:
        return set(), "no_diagnosis"
    if len(strong) > 1:
        return strong, "mixed"
    if ordered[0][1] - ordered[1][1] < margin:
        return set(), "ambiguous"
    return strong, "single_label"


def label_metrics(examples: list[dict], threshold: float, margin: float) -> dict:
    counts = {label: Counter() for label in LABELS}
    exact = 0
    covered = 0
    statuses = Counter()
    for example in examples:
        predicted, status = predicted_set(example["nli"], threshold, margin)
        actual = example["human"]["labels"]
        statuses[status] += 1
        exact += predicted == actual
        covered += status not in {"ambiguous", "no_diagnosis"}
        for label in LABELS:
            if label in predicted and label in actual:
                counts[label]["tp"] += 1
            elif label in predicted:
                counts[label]["fp"] += 1
            elif label in actual:
                counts[label]["fn"] += 1

    per_label = {}
    for label, values in counts.items():
        tp, fp, fn = values["tp"], values["fp"], values["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }
    return {
        "n": len(examples),
        "threshold": threshold,
        "margin": margin,
        "exact_set_accuracy": exact / len(examples) if examples else 0.0,
        "coverage": covered / len(examples) if examples else 0.0,
        "macro_f1": sum(v["f1"] for v in per_label.values()) / len(LABELS),
        "per_label": per_label,
        "statuses": dict(statuses),
    }


def choose_thresholds(examples: list[dict]) -> tuple[float, float, dict]:
    candidates = []
    for threshold_step in range(30, 91, 5):
        for margin_step in range(0, 31, 5):
            threshold = threshold_step / 100
            margin = margin_step / 100
            metrics = label_metrics(examples, threshold, margin)
            candidates.append(
                (
                    metrics["macro_f1"],
                    metrics["exact_set_accuracy"],
                    metrics["coverage"],
                    -threshold,
                    -margin,
                    threshold,
                    margin,
                    metrics,
                )
            )
    best = max(candidates)
    return best[5], best[6], best[7]


def summarize_all(records: list[dict], threshold: float, margin: float) -> dict:
    by_pipeline = defaultdict(list)
    decisions = []
    for record in records:
        expressed, status = predicted_set(record, threshold, margin)
        predicted_alignment = (
            status == "single_label" and expressed == {record["predicted_label"]}
        )
        gold_alignment = (
            status == "single_label" and expressed == {record["gold_label"]}
        )
        decision = {
            **record,
            "decision_threshold": threshold,
            "decision_margin": margin,
            "expressed_labels": sorted(expressed),
            "expression_status": status,
            "predicted_label_alignment": predicted_alignment,
            "gold_label_alignment": gold_alignment,
        }
        decisions.append(decision)
        by_pipeline[record["pipeline"]].append(decision)

    summary = {}
    for pipeline, rows in by_pipeline.items():
        status_counts = Counter(row["expression_status"] for row in rows)
        summary[pipeline] = {
            "n": len(rows),
            "status_distribution": dict(status_counts),
            "predicted_label_alignment": sum(
                row["predicted_label_alignment"] for row in rows
            )
            / len(rows),
            "gold_label_alignment": sum(
                row["gold_label_alignment"] for row in rows
            )
            / len(rows),
            "baseline_prediction_accuracy": sum(
                row["prediction_matches_gold"] for row in rows
            )
            / len(rows),
        }
    return {"decisions": decisions, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument(
        "--key",
        default=str(OUTPUT_DIR / "human_rationale_sample_key.json"),
    )
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--split-seed", type=int, default=20260730)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    nli_records = load_all_nli(output_dir)
    by_pair = {
        (record["pipeline"], record["uid"]): record for record in nli_records
    }
    annotations = load_annotations(Path(args.annotations))
    key = load_key(Path(args.key))
    examples = []
    for item_id, human in annotations.items():
        if item_id not in key:
            raise ValueError(f"{item_id} is absent from the private sample key")
        metadata = key[item_id]
        pair = (metadata["pipeline"], metadata["uid"])
        if pair not in by_pair:
            raise ValueError(f"No NLI score for {pair}")
        examples.append(
            {"item_id": item_id, "human": human, "nli": by_pair[pair]}
        )

    random.Random(args.split_seed).shuffle(examples)
    midpoint = len(examples) // 2
    calibration = examples[:midpoint]
    held_out = examples[midpoint:]
    threshold, margin, calibration_metrics = choose_thresholds(calibration)
    test_metrics = label_metrics(held_out, threshold, margin)

    report = {
        "audit_version": AUDIT_VERSION,
        "human_examples": len(examples),
        "calibration_examples": len(calibration),
        "held_out_examples": len(held_out),
        "selected_threshold": threshold,
        "selected_margin": margin,
        "calibration_metrics": calibration_metrics,
        "held_out_metrics": test_metrics,
    }
    (output_dir / "calibration_report.json").write_text(
        json.dumps(report, indent=2)
    )

    all_results = summarize_all(nli_records, threshold, margin)
    with (output_dir / "all_pipeline_decisions.jsonl").open("w") as f:
        for record in all_results["decisions"]:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    (output_dir / "all_pipeline_summary.json").write_text(
        json.dumps(
            {
                "audit_version": AUDIT_VERSION,
                "threshold": threshold,
                "margin": margin,
                "pipelines": all_results["summary"],
            },
            indent=2,
        )
    )

    print(json.dumps(report, indent=2))
    print(f"Saved calibrated decisions and summaries under {output_dir}")


if __name__ == "__main__":
    main()
