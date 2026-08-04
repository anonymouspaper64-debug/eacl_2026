#!/usr/bin/env python3
"""Regenerate rationales from the three preserved, original pipeline labels.

This script never regenerates or changes an error label. It reads the labels
already stored in pipeline-responses, applies the authoritative-diagnosis
rationale prompt, and checkpoints every generated response.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
DATASET = EXPERIMENT_DIR / "datasets" / "experiment_set.jsonl"
PROMPT = HERE / "prompts" / "hint_rationale.txt"
OUTPUT_DIR = HERE / "outputs" / "updated_rationales_existing_labels"
MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"

VALID_LABELS = {"wrong_arity", "antecedent_mismatch", "wrong_rule", "correct"}
ACTION_BY_LABEL = {
    "wrong_arity": "HINT_MIN",
    "antecedent_mismatch": "HINT_MED",
    "wrong_rule": "HINT_MED",
    "correct": "CORRECT",
}
PIPELINES = {
    "b0": {
        "name": "prompt_only",
        "source": EXPERIMENT_DIR
        / "pipeline-responses"
        / "b0_no_message_bart.json",
        "label_field": "b0_detected_error",
    },
    "b1": {
        "name": "finetuned",
        "source": EXPERIMENT_DIR
        / "pipeline-responses"
        / "b1_no_message_bart.json",
        "label_field": "b1_detected_error",
    },
    "verifier": {
        "name": "symbolic",
        "source": EXPERIMENT_DIR
        / "pipeline-responses"
        / "main_no_message_bart.json",
        "label_field": "label",
    },
}


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_source(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("results"), list):
        raise ValueError(f"{path}: expected a JSON object containing results")
    return value["results"]


def extract_object(raw: str) -> tuple[dict, bool]:
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            return value, False
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return value, False
        except json.JSONDecodeError:
            pass

    # Tolerate a final JSON string cut off by the token limit. This repairs
    # formatting only; it never changes the model's action or rationale.
    action_match = re.search(r'"hint_action"\s*:\s*"([^"]+)"', raw)
    rationale_match = re.search(r'"hint_rationale"\s*:\s*"', raw)
    if action_match and rationale_match:
        remainder = raw[rationale_match.end() :]
        characters: list[str] = []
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
            }, True

    raise ValueError(f"Model response is not valid JSON: {raw[:300]!r}")


def user_prompt(record: dict, diagnosis: str) -> str:
    return (
        "CLEAN_PROOF_BOARD:\n"
        + json.dumps(record["clean_proof_board"], ensure_ascii=False, indent=2)
        + "\n\nSTUDENT_ACTION:\n"
        + f"Clicked rule: {record['clicked_rule']}\n"
        + "Selected formulas: "
        + json.dumps(record["selected_formulas"], ensure_ascii=False)
        + "\n\nDIAGNOSIS:\n"
        + diagnosis
    )


def validate_source(
    source_rows: list[dict],
    by_uid: dict[str, dict],
    label_field: str,
    source_path: Path,
) -> None:
    if len(source_rows) != 600 or len({row["uid"] for row in source_rows}) != 600:
        raise ValueError(f"{source_path}: expected 600 unique records")
    for row in source_rows:
        uid = row["uid"]
        if uid not in by_uid:
            raise ValueError(f"{source_path}: unknown UID {uid}")
        record = by_uid[uid]
        if (
            row.get("clicked_rule") != record.get("clicked_rule")
            or row.get("selected_formulas") != record.get("selected_formulas")
        ):
            raise ValueError(f"{source_path}: action mismatch for UID {uid}")
        if row.get(label_field) not in VALID_LABELS:
            raise ValueError(
                f"{source_path}: invalid {label_field} for UID {uid}: "
                f"{row.get(label_field)!r}"
            )


def generate_pipeline(
    *,
    key: str,
    config: dict,
    by_uid: dict[str, dict],
    generate,
    system_prompt: str,
    output_dir: Path,
    restart: bool,
    max_records: int | None,
) -> None:
    source_path: Path = config["source"]
    label_field: str = config["label_field"]
    source_rows = load_source(source_path)
    validate_source(source_rows, by_uid, label_field, source_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / f".{key}_updated_rationales_progress.jsonl"
    final_path = output_dir / f"{key}_updated_rationales.json"
    if restart:
        progress_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)

    completed: dict[str, dict] = {}
    if progress_path.exists():
        for row in load_jsonl(progress_path):
            completed[row["uid"]] = row

    selected = (
        source_rows[:max_records] if max_records is not None else source_rows
    )
    selected_uids = {row["uid"] for row in selected}
    completed = {
        uid: row for uid, row in completed.items() if uid in selected_uids
    }
    print(
        f"{key}: {len(selected)} records; "
        f"{len(completed)} complete; {len(selected) - len(completed)} pending"
    )

    with progress_path.open("a", encoding="utf-8") as progress:
        for position, source_row in enumerate(selected, start=1):
            uid = source_row["uid"]
            if uid in completed:
                continue

            record = by_uid[uid]
            diagnosis = source_row[label_field]
            raw = generate(system_prompt, user_prompt(record, diagnosis))
            parsed, repaired = extract_object(raw)
            rationale = parsed.get("hint_rationale")
            action = parsed.get("hint_action")
            expected_action = ACTION_BY_LABEL[diagnosis]

            if not isinstance(rationale, str) or not rationale.strip():
                raise ValueError(f"{uid}: missing hint_rationale")
            if action != expected_action:
                raise ValueError(
                    f"{uid}: diagnosis {diagnosis} requires {expected_action}, "
                    f"but the model returned {action!r}"
                )

            result = {
                "uid": uid,
                "pipeline": config["name"],
                "gold_label": record["label"],
                "predicted_label": diagnosis,
                "prediction_matches_gold": diagnosis == record["label"],
                "problem_id": record.get("problem_id"),
                "clicked_rule": record["clicked_rule"],
                "selected_formulas": record["selected_formulas"],
                "hint_action": action,
                "hint_rationale": rationale.strip(),
                "source_label_file": str(source_path),
                "source_label_field": label_field,
                "response_repaired": repaired,
                "raw_response": raw,
            }
            progress.write(json.dumps(result, ensure_ascii=False) + "\n")
            progress.flush()
            completed[uid] = result
            print(
                f"[{key} {position}/{len(selected)}] {uid}: "
                f"LABEL={diagnosis} ACTION={action} "
                f"RATIONALE={rationale.strip()[:100]}"
            )

    ordered = [completed[row["uid"]] for row in selected]
    final_path.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(ordered)} records to {final_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate updated rationales from preserved B0, B1, and verifier "
            "labels without regenerating any labels."
        )
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        choices=("all", *PIPELINES),
        default=["all"],
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--prompt-file", type=Path, default=PROMPT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate dataset/source alignment without loading the model.",
    )
    args = parser.parse_args()

    dataset = load_jsonl(args.dataset)
    if len(dataset) != 600 or len({row["uid"] for row in dataset}) != 600:
        raise ValueError("Dataset must contain exactly 600 unique records")
    by_uid = {row["uid"]: row for row in dataset}

    requested = (
        list(PIPELINES)
        if "all" in args.pipelines
        else list(dict.fromkeys(args.pipelines))
    )
    for key in requested:
        config = PIPELINES[key]
        validate_source(
            load_source(config["source"]),
            by_uid,
            config["label_field"],
            config["source"],
        )
    print(
        "Validated preserved labels and actions for: "
        + ", ".join(requested)
    )
    if args.validate_only:
        return

    sys.path.insert(0, str(EXPERIMENT_DIR))
    from generate_pipeline_feedback import create_mlx_generator

    generate = create_mlx_generator(args.model, args.max_new_tokens)
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    for key in requested:
        generate_pipeline(
            key=key,
            config=PIPELINES[key],
            by_uid=by_uid,
            generate=generate,
            system_prompt=system_prompt,
            output_dir=args.output_dir,
            restart=args.restart,
            max_records=args.max_records,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; progress is saved. Rerun to resume.")
        raise SystemExit(130)
