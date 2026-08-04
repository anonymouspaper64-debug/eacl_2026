#!/usr/bin/env python3
"""Generate hint rationales from fixed, previously generated error labels."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
DATASET = EXPERIMENT_DIR / "experiment_dataset_v2" / "experiment_set_v2.jsonl"
LABELS = HERE / "outputs" / "error_labels" / "prompt_only.json"
PROMPT = HERE / "prompts" / "hint_rationale.txt"
OUTPUT_DIR = HERE / "outputs" / "hint_rationales"
MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
VALID_LABELS = {"wrong_arity", "antecedent_mismatch", "wrong_rule", "correct"}
ACTION_BY_LABEL = {
    "wrong_arity": "HINT_MIN",
    "antecedent_mismatch": "HINT_MED",
    "wrong_rule": "HINT_MED",
    "correct": "CORRECT",
}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def extract_object(raw: str) -> dict:
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass

    # Match the existing pipeline's tolerant behavior for a response whose
    # final JSON quote/brace was cut off by the generation limit.  Recover only
    # the two fields required by the prompt, and retain the repair flag.
    action_match = re.search(r'"hint_action"\s*:\s*"([^"]+)"', raw)
    rationale_match = re.search(r'"hint_rationale"\s*:\s*"', raw)
    if action_match and rationale_match:
        remainder = raw[rationale_match.end() :]
        characters = []
        escaped = False
        for character in remainder:
            if escaped:
                characters.append(character)
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                break
            else:
                characters.append(character)
        rationale = "".join(characters).strip()
        sentence = re.search(r"^(.+?[.!?])(?:\s|$)", rationale)
        if sentence:
            rationale = sentence.group(1).strip()
        if rationale:
            return {
                "hint_action": action_match.group(1),
                "hint_rationale": rationale,
                "_response_repaired": True,
            }
    raise ValueError(f"Model response is not valid JSON: {raw[:200]!r}")


def user_prompt(record: dict, label: str) -> str:
    return (
        "CLEAN_PROOF_BOARD:\n"
        + json.dumps(record["clean_proof_board"], ensure_ascii=False, indent=2)
        + "\n\nSTUDENT_ACTION:\n"
        + f"Clicked rule: {record['clicked_rule']}\n"
        + "Selected formulas: "
        + json.dumps(record["selected_formulas"], ensure_ascii=False)
        + "\n\nDIAGNOSIS:\n"
        + label
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--prompt-file", type=Path, default=PROMPT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--filter-label", choices=sorted(VALID_LABELS))
    parser.add_argument("--run-name", default="prompt_only_new")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    dataset = load_jsonl(args.dataset)
    if len(dataset) != 600 or len({row["uid"] for row in dataset}) != 600:
        raise ValueError("Dataset must contain exactly 600 unique records")
    by_uid = {row["uid"]: row for row in dataset}

    saved_labels = json.loads(args.labels.read_text())
    if not isinstance(saved_labels, list) or len(saved_labels) != 600:
        raise ValueError("Label input must contain exactly 600 records")
    if len({row["uid"] for row in saved_labels}) != 600:
        raise ValueError("Label input contains duplicate UIDs")
    for row in saved_labels:
        if row["uid"] not in by_uid:
            raise ValueError(f"Unknown UID in labels: {row['uid']}")
        if row.get("predicted_label") not in VALID_LABELS:
            raise ValueError(f"Invalid saved label for {row['uid']}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.filter_label:
        saved_labels = [
            row
            for row in saved_labels
            if row["predicted_label"] == args.filter_label
        ]
        if not saved_labels:
            raise ValueError(f"No records have label {args.filter_label!r}")

    progress_path = args.output_dir / f".{args.run_name}_progress.jsonl"
    final_path = args.output_dir / f"{args.run_name}.json"
    if args.restart:
        progress_path.unlink(missing_ok=True)

    completed = {}
    if progress_path.exists():
        for row in load_jsonl(progress_path):
            # Normalize checkpoints produced by the first generator revision:
            # its stored action and model-reported action were audited to match.
            if "model_reported_hint_action" in row:
                row["hint_action"] = row["model_reported_hint_action"]
                row.pop("model_reported_hint_action", None)
            expected = ACTION_BY_LABEL[row["predicted_label"]]
            row.setdefault("expected_hint_action", expected)
            row.setdefault(
                "hint_action_matches_label",
                row.get("hint_action") == expected,
            )
            row.setdefault("response_repaired", False)
            row.pop("retried_for_format", None)
            completed[row["uid"]] = row
    total = (
        min(len(saved_labels), args.max_records)
        if args.max_records is not None
        else len(saved_labels)
    )
    print(f"{args.run_name}: {len(completed)}/{total} already complete")
    if args.validate_only:
        print("Validation passed; saved labels will be reused without modification.")
        return

    sys.path.insert(0, str(EXPERIMENT_DIR))
    from generate_pipeline_feedback import create_mlx_generator

    generate = create_mlx_generator(args.model, args.max_new_tokens)
    system = args.prompt_file.read_text()
    generated = 0
    with progress_path.open("a", encoding="utf-8") as progress:
        for position, label_row in enumerate(saved_labels, start=1):
            uid = label_row["uid"]
            if uid in completed:
                continue
            if args.max_records is not None and generated >= args.max_records:
                break
            record = by_uid[uid]
            fixed_label = label_row["predicted_label"]
            prompt = user_prompt(record, fixed_label)
            raw = generate(system, prompt)
            parsed = extract_object(raw)
            rationale = parsed.get("hint_rationale")
            if not isinstance(rationale, str) or not rationale.strip():
                raise ValueError(f"{uid}: missing hint_rationale in {raw[:200]!r}")
            hint_action = parsed.get("hint_action")
            if hint_action not in set(ACTION_BY_LABEL.values()):
                raise ValueError(f"{uid}: invalid hint_action {hint_action!r}")
            expected_action = ACTION_BY_LABEL[fixed_label]

            result = {
                "uid": uid,
                "pipeline": args.run_name,
                "label": record["label"],
                "primary_error_raw": record.get("primary_error_raw"),
                "problem_id": record.get("problem_id"),
                "clicked_rule": record["clicked_rule"],
                "selected_formulas": record["selected_formulas"],
                "predicted_label": fixed_label,
                "hint_action": hint_action,
                "hint_rationale": rationale.strip(),
                "expected_hint_action": expected_action,
                "hint_action_matches_label": hint_action == expected_action,
                "source_label_file": str(args.labels),
                "response_repaired": bool(parsed.get("_response_repaired")),
                "raw_response": raw,
            }
            progress.write(json.dumps(result, ensure_ascii=False) + "\n")
            progress.flush()
            completed[uid] = result
            generated += 1
            print(
                f"[{position}/{total}] {uid}: LABEL={fixed_label} "
                f"ACTION={result['hint_action']} "
                f"RATIONALE={rationale.strip()[:100]}"
            )

    selected = (
        saved_labels[: args.max_records]
        if args.max_records is not None
        else saved_labels
    )
    ordered = [completed[row["uid"]] for row in selected if row["uid"] in completed]
    final_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {len(ordered)}/{total} records to {final_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; progress is saved. Rerun the same command to resume.")
        raise SystemExit(130)
