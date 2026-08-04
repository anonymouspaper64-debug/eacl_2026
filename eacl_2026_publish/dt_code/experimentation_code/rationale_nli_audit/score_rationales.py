"""Score which diagnoses each rationale explicitly expresses using BART-MNLI."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    AUDIT_VERSION,
    EXPECTED_EXPERIMENT_SIZE,
    EXPECTED_GOLD_PER_LABEL,
    HYPOTHESES,
    LABELS,
    MODEL_NAME,
    OUTPUT_DIR,
    PIPELINES,
    normalize_label,
)


def load_records(path: Path) -> list[dict]:
    with path.open() as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return data["results"]
    raise ValueError(f"{path} must contain a list or a results list")


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_label_ids(model) -> dict[str, int]:
    labels = {
        int(index): str(label).lower()
        for index, label in model.config.id2label.items()
    }
    result = {}
    for wanted in ("entailment", "neutral", "contradiction"):
        matches = [index for index, label in labels.items() if wanted in label]
        if len(matches) != 1:
            raise ValueError(
                f"Could not uniquely resolve {wanted!r} from id2label={labels}"
            )
        result[wanted] = matches[0]
    return result


def validate_input(
    records: list[dict],
    prediction_field: str,
    gold_label_field: str,
    path: Path,
    require_full_experiment: bool = True,
) -> None:
    if require_full_experiment and len(records) != EXPECTED_EXPERIMENT_SIZE:
        raise ValueError(
            f"{path} contains {len(records)} records; expected exactly "
            f"{EXPECTED_EXPERIMENT_SIZE}"
        )

    seen = set()
    gold_counts = Counter()
    for index, record in enumerate(records):
        uid = record.get("uid")
        if not uid or uid in seen:
            raise ValueError(f"Missing or duplicate UID at {path}:{index}")
        seen.add(uid)
        if not str(record.get("hint_rationale") or "").strip():
            raise ValueError(f"Empty hint_rationale for {uid} in {path}")
        gold_label = normalize_label(record.get(gold_label_field))
        if gold_label is None:
            raise ValueError(f"Invalid gold label for {uid} in {path}")
        gold_counts[gold_label] += 1
        if normalize_label(record.get(prediction_field)) is None:
            raise ValueError(
                f"Invalid {prediction_field} for {uid} in {path}: "
                f"{record.get(prediction_field)!r}"
            )

    expected_counts = {label: EXPECTED_GOLD_PER_LABEL for label in LABELS}
    if require_full_experiment and dict(gold_counts) != expected_counts:
        raise ValueError(
            f"{path} has gold distribution {dict(gold_counts)}; expected "
            f"{expected_counts}"
        )


def score_pipeline(
    tokenizer,
    model,
    label_ids: dict[str, int],
    device: str,
    pipeline: dict,
    output_dir: Path,
    batch_size: int,
    max_length: int,
) -> dict:
    records = load_records(pipeline["path"])
    validate_input(
        records,
        pipeline["prediction_field"],
        pipeline.get("gold_label_field", "label"),
        pipeline["path"],
        pipeline.get("require_full_experiment", True),
    )

    template_index = [
        (label, hypothesis)
        for label in LABELS
        for hypothesis in HYPOTHESES[label]
    ]
    pairs = [
        (record["hint_rationale"].strip(), hypothesis)
        for record in records
        for _, hypothesis in template_index
    ]
    probabilities = []
    raw_logits = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        encoded = tokenizer(
            [premise for premise, _ in batch],
            [hypothesis for _, hypothesis in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            logits = model(**encoded).logits
            batch_probs = logits.softmax(dim=-1).detach().cpu()
        raw_logits.extend(logits.detach().cpu().tolist())
        probabilities.extend(batch_probs.tolist())
        done = min(start + batch_size, len(pairs))
        print(
            f"\r{pipeline['name']}: scored {done}/{len(pairs)} NLI pairs",
            end="",
            flush=True,
        )
    print()

    output_path = output_dir / f"{pipeline['name']}_nli.jsonl"
    label_accuracy = 0
    with output_path.open("w") as out:
        for index, record in enumerate(records):
            score_by_label = {}
            template_scores = {label: [] for label in LABELS}
            for template_offset, (label, hypothesis) in enumerate(template_index):
                flat_index = index * len(template_index) + template_offset
                probability = probabilities[flat_index]
                values = {
                    name: probability[class_index]
                    for name, class_index in label_ids.items()
                }
                values["entailment_logit"] = raw_logits[flat_index][
                    label_ids["entailment"]
                ]
                template_scores[label].append(
                    {"hypothesis": hypothesis, **values}
                )

            for label in LABELS:
                # Original method: select the paraphrase with maximum
                # three-way entailment probability for this class.
                best = max(
                    template_scores[label],
                    key=lambda values: values["entailment"],
                )
                best_logit = max(
                    template_scores[label],
                    key=lambda values: values["entailment_logit"],
                )
                score_by_label[label] = {
                    "entailment": best["entailment"],
                    "neutral": best["neutral"],
                    "contradiction": best["contradiction"],
                    "entailment_logit": best["entailment_logit"],
                    "best_hypothesis": best["hypothesis"],
                    "max_entailment_logit": best_logit["entailment_logit"],
                    "max_logit_hypothesis": best_logit["hypothesis"],
                }

            predicted_label = normalize_label(
                record[pipeline["prediction_field"]]
            )
            gold_label = normalize_label(
                record[pipeline.get("gold_label_field", "label")]
            )
            label_accuracy += predicted_label == gold_label
            output = {
                "audit_version": AUDIT_VERSION,
                "uid": record["uid"],
                "pipeline": pipeline["name"],
                "rationale": record["hint_rationale"].strip(),
                "predicted_label": predicted_label,
                "gold_label": gold_label,
                "prediction_matches_gold": predicted_label == gold_label,
                "gold_primary_error_raw": record.get("primary_error_raw"),
                "nli_scores": score_by_label,
                "nli_template_scores": template_scores,
            }
            out.write(json.dumps(output, ensure_ascii=False) + "\n")

    return {
        "pipeline": pipeline["name"],
        "records": len(records),
        "nli_pairs": len(pairs),
        "prediction_matches_gold": label_accuracy,
        "prediction_accuracy": label_accuracy / len(records),
        "output": str(output_path),
        "gold_distribution": Counter(
            normalize_label(record[pipeline.get("gold_label_field", "label")])
            for record in records
        ),
        "prediction_distribution": Counter(
            normalize_label(record[pipeline["prediction_field"]])
            for record in records
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--all-pipelines",
        action="store_true",
        help="Score the three configured baselines",
    )
    parser.add_argument("--pipeline", choices=[p["name"] for p in PIPELINES])
    parser.add_argument(
        "--input",
        type=Path,
        help="Score one custom JSON input instead of a configured pipeline",
    )
    parser.add_argument("--pipeline-name")
    parser.add_argument("--prediction-field")
    parser.add_argument("--gold-label-field", default="label")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    custom_values = (args.input, args.pipeline_name, args.prediction_field)
    if any(custom_values) and not all(custom_values):
        parser.error(
            "--input, --pipeline-name, and --prediction-field must be used together"
        )
    if not args.all_pipelines and not args.pipeline and not args.input:
        parser.error("use --all-pipelines, --pipeline, or a custom --input")
    if args.input and (args.all_pipelines or args.pipeline):
        parser.error("custom --input cannot be combined with configured pipelines")
    if args.batch_size < 1 or args.max_length < 16:
        parser.error("invalid batch size or max length")

    if args.input:
        selected = (
            {
                "name": args.pipeline_name,
                "path": args.input,
                "prediction_field": args.prediction_field,
                "gold_label_field": args.gold_label_field,
                "require_full_experiment": False,
            },
        )
    else:
        selected = (
            PIPELINES
            if args.all_pipelines
            else tuple(p for p in PIPELINES if p["name"] == args.pipeline)
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    print(f"Loading {args.model} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model = model.to(device).eval()
    label_ids = resolve_label_ids(model)

    summaries = []
    for pipeline in selected:
        summaries.append(
            score_pipeline(
                tokenizer,
                model,
                label_ids,
                device,
                pipeline,
                output_dir,
                args.batch_size,
                args.max_length,
            )
        )

    summary_path = output_dir / "nli_summary.json"
    with summary_path.open("w") as f:
        json.dump(
            {
                "audit_version": AUDIT_VERSION,
                "model": args.model,
                "hypotheses": HYPOTHESES,
                "pipelines": summaries,
            },
            f,
            indent=2,
            default=dict,
        )
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
