"""Report original max-template and normalized four-way NLI agreement."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from config import AUDIT_VERSION, LABELS, OUTPUT_DIR


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def normalized_entailment(record: dict) -> dict[str, float]:
    """Softmax each class's best-template entailment logit across labels."""
    logits = {
        label: record["nli_scores"][label]["max_entailment_logit"]
        for label in LABELS
    }
    maximum = max(logits.values())
    raw = {label: math.exp(value - maximum) for label, value in logits.items()}
    total = sum(raw.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{record['pipeline']}:{record['uid']} has invalid scores")
    return {label: value / total for label, value in raw.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=["prompt_only", "finetuned", "symbolic"],
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)

    decisions = []
    by_pipeline = defaultdict(list)
    for pipeline in args.pipelines:
        path = output_dir / f"{pipeline}_nli.jsonl"
        for record in load_jsonl(path):
            if record.get("audit_version") != AUDIT_VERSION:
                raise ValueError(
                    f"{path} was produced by {record.get('audit_version')!r}; "
                    f"rerun score_rationales.py for {AUDIT_VERSION!r}"
                )
            probabilities = normalized_entailment(record)
            original_max_label = max(
                LABELS,
                key=lambda label: record["nli_scores"][label]["entailment"],
            )
            four_way_label = max(LABELS, key=probabilities.get)
            decision = {
                **record,
                "four_way_probabilities": probabilities,
                "original_max_label": original_max_label,
                "four_way_label": four_way_label,
                "original_max_predicted_label_alignment": (
                    original_max_label == record["predicted_label"]
                ),
                "original_max_gold_label_alignment": (
                    original_max_label == record["gold_label"]
                ),
                "four_way_predicted_label_alignment": (
                    four_way_label == record["predicted_label"]
                ),
                "four_way_gold_label_alignment": (
                    four_way_label == record["gold_label"]
                ),
            }
            decisions.append(decision)
            by_pipeline[pipeline].append(decision)

    summaries = {}
    for pipeline, rows in by_pipeline.items():
        original_expressed = Counter(row["original_max_label"] for row in rows)
        four_way_expressed = Counter(row["four_way_label"] for row in rows)
        summaries[pipeline] = {
            "n": len(rows),
            "pipeline_label_to_gold_accuracy": sum(
                row["prediction_matches_gold"] for row in rows
            )
            / len(rows),
            "original_max": {
                "method": (
                    "maximum three-way entailment probability over five "
                    "templates per class, followed by class argmax"
                ),
                "expressed_label_distribution": dict(original_expressed),
                "rationale_to_pipeline_label_agreement": sum(
                    row["original_max_predicted_label_alignment"] for row in rows
                )
                / len(rows),
                "rationale_to_gold_label_agreement": sum(
                    row["original_max_gold_label_alignment"] for row in rows
                )
                / len(rows),
            },
            "four_way": {
                "method": (
                    "softmax across the best-template entailment logit for "
                    "each of four classes, followed by argmax"
                ),
                "expressed_label_distribution": dict(four_way_expressed),
                "rationale_to_pipeline_label_agreement": sum(
                    row["four_way_predicted_label_alignment"] for row in rows
                )
                / len(rows),
                "rationale_to_gold_label_agreement": sum(
                    row["four_way_gold_label_alignment"] for row in rows
                )
                / len(rows),
                "mean_pipeline_target_probability": sum(
                    row["four_way_probabilities"][row["predicted_label"]]
                    for row in rows
                )
                / len(rows),
            },
        }

    with (output_dir / "max_and_four_way_nli_decisions.jsonl").open("w") as f:
        for decision in decisions:
            f.write(json.dumps(decision, ensure_ascii=False) + "\n")
    report = {
        "audit_version": AUDIT_VERSION,
        "human_calibration_used": False,
        "pipelines": summaries,
    }
    (output_dir / "max_and_four_way_nli_summary.json").write_text(
        json.dumps(report, indent=2)
    )
    print(json.dumps(report, indent=2))
    print(
        "Saved report to "
        f"{output_dir / 'max_and_four_way_nli_summary.json'}"
    )


if __name__ == "__main__":
    main()
