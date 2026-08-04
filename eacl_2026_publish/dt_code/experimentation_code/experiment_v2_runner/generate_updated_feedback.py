#!/usr/bin/env python3
"""Generate feedback from updated, authoritative rationales.

The model receives no gold label or pipeline-predicted label. The proof board
is filtered to selected formulas/lines and excludes derivation-rule identities
and all unselected formulas.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
DATASET = EXPERIMENT_DIR / "datasets" / "experiment_set.jsonl"
INPUT_DIR = HERE / "outputs" / "updated_rationales_existing_labels"
OUTPUT_DIR = HERE / "outputs" / "updated_feedback_existing_labels"
PROMPT = HERE / "prompts" / "feedback.txt"
MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
MAX_FORMAT_ATTEMPTS = 3

PIPELINES = {
    "b0": "b0_updated_rationales.json",
    "b1": "b1_updated_rationales.json",
    "verifier": "verifier_updated_rationales.json",
}


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_records(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        return value
    if isinstance(value, dict) and isinstance(value.get("results"), list):
        return value["results"]
    raise ValueError(f"{path}: expected a JSON list or a results list")


def strip_balanced_outer_parentheses(formula: str) -> str:
    value = re.sub(r"\s+", "", formula)
    while value.startswith("(") and value.endswith(")"):
        depth = 0
        encloses_all = True
        for index, character in enumerate(value):
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
                if depth == 0 and index != len(value) - 1:
                    encloses_all = False
                    break
            if depth < 0:
                encloses_all = False
                break
        if not encloses_all or depth != 0:
            break
        value = value[1:-1]
    return value


def filtered_proof_board(dataset_record: dict, selected_formulas: list[str]) -> dict:
    selected_keys = {
        strip_balanced_outer_parentheses(formula) for formula in selected_formulas
    }
    board = dataset_record.get("clean_proof_board", {})
    selected_lines = []
    for line in board.get("active_board_lines", []):
        formula = str(line.get("formula", ""))
        if strip_balanced_outer_parentheses(formula) in selected_keys:
            # Do not expose the line's derivation rule or justification: either
            # could reveal an alternative-rule identity.
            selected_lines.append(
                {
                    "line": line.get("line"),
                    "formula": formula,
                }
            )
    return {
        "problem_id": board.get("problem_id", dataset_record.get("problem_id")),
        "selected_lines": selected_lines,
    }


def build_user_prompt(rationale_record: dict, dataset_record: dict) -> str:
    # Gold and predicted labels are deliberately not included.
    board = filtered_proof_board(
        dataset_record,
        rationale_record["selected_formulas"],
    )
    return (
        "FILTERED_PROOF_BOARD:\n"
        + json.dumps(board, ensure_ascii=False, indent=2)
        + "\n\nSTUDENT_ACTION:\n"
        + f"- Clicked rule: {rationale_record['clicked_rule']}\n"
        + "- Selected formulas: "
        + json.dumps(
            rationale_record["selected_formulas"],
            ensure_ascii=False,
        )
        + "\n\nAUTHORITATIVE_HINT:\n"
        + f"- Action: {rationale_record['hint_action']}\n"
        + f"- Rationale: {rationale_record['hint_rationale']}"
    )


def extract_feedback(raw: str) -> str:
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            feedback = value.get("feedback_text")
            if isinstance(feedback, str) and feedback.strip():
                return feedback.strip()
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", raw)
    if match:
        try:
            value = json.loads(match.group(0))
            feedback = value.get("feedback_text")
            if isinstance(feedback, str) and feedback.strip():
                return feedback.strip()
        except (json.JSONDecodeError, AttributeError):
            pass
    raise ValueError(f"Model response lacks valid feedback_text JSON: {raw[:300]!r}")


def generate_valid_feedback(
    generate,
    system_prompt: str,
    user_prompt: str,
    *,
    max_attempts: int = MAX_FORMAT_ATTEMPTS,
) -> tuple[str, str]:
    """Generate feedback, retrying responses that are not valid JSON."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    raw = ""
    for attempt in range(1, max_attempts + 1):
        retry_prompt = user_prompt
        if attempt > 1:
            retry_prompt += (
                "\n\nIMPORTANT FORMAT CORRECTION:\n"
                "Your previous response was not valid JSON. Return exactly one "
                "JSON object with a non-empty feedback_text string. Escape any "
                "quotation marks inside the string."
            )
        raw = generate(system_prompt, retry_prompt)
        try:
            return extract_feedback(raw), raw
        except ValueError:
            if attempt == max_attempts:
                raise
            print(
                f"  Invalid feedback JSON (attempt {attempt}/{max_attempts}); "
                "retrying...",
                file=sys.stderr,
            )

    raise RuntimeError("unreachable")


def load_progress(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {row["uid"]: row for row in load_jsonl(path)}


def append_progress(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def generate_pipeline(
    *,
    key: str,
    input_dir: Path,
    output_dir: Path,
    dataset_by_uid: dict[str, dict],
    system_prompt: str,
    generate,
    restart: bool,
    max_records: int | None,
) -> None:
    input_path = input_dir / PIPELINES[key]
    records = load_records(input_path)
    if len(records) != 600 or len({row["uid"] for row in records}) != 600:
        raise ValueError(f"{input_path}: expected 600 unique rationale records")

    selected = records[:max_records] if max_records is not None else records
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / f".{key}_updated_feedback_progress.jsonl"
    final_path = output_dir / f"{key}_updated_feedback.json"
    if restart:
        progress_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
    completed = load_progress(progress_path)
    selected_uids = {row["uid"] for row in selected}
    completed = {
        uid: row for uid, row in completed.items() if uid in selected_uids
    }

    print(
        f"{key}: {len(selected)} records; {len(completed)} complete; "
        f"{len(selected) - len(completed)} pending"
    )
    for position, rationale_record in enumerate(selected, start=1):
        uid = rationale_record["uid"]
        if uid in completed:
            continue
        if uid not in dataset_by_uid:
            raise ValueError(f"{input_path}: unknown UID {uid}")

        # There is intentionally no semantic validation or reconciliation of
        # hint_action and hint_rationale. Both are passed through unchanged.
        user_prompt = build_user_prompt(
            rationale_record,
            dataset_by_uid[uid],
        )
        feedback, raw = generate_valid_feedback(
            generate,
            system_prompt,
            user_prompt,
        )
        result = dict(rationale_record)
        result.update(
            {
                "feedback_text": feedback,
                "feedback_raw_response": raw,
                "feedback_context_policy": (
                    "selected proof lines only; no labels or rule identities"
                ),
            }
        )
        append_progress(progress_path, result)
        completed[uid] = result
        print(
            f"[{key} {position}/{len(selected)}] {uid}: "
            f"{feedback[:120]}"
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
            "Generate feedback from updated rationales without passing gold "
            "or predicted labels to the feedback model."
        )
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        choices=("all", *PIPELINES),
        default=["all"],
    )
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--prompt-file", type=Path, default=PROMPT)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    dataset = load_jsonl(args.dataset)
    dataset_by_uid = {row["uid"]: row for row in dataset}
    if len(dataset) != 600 or len(dataset_by_uid) != 600:
        raise ValueError("Dataset must contain exactly 600 unique records")

    requested = (
        list(PIPELINES)
        if "all" in args.pipelines
        else list(dict.fromkeys(args.pipelines))
    )
    for key in requested:
        records = load_records(args.input_dir / PIPELINES[key])
        if len(records) != 600 or len({row["uid"] for row in records}) != 600:
            raise ValueError(
                f"{args.input_dir / PIPELINES[key]}: "
                "expected 600 unique records"
            )
    print("Validated updated rationale files for: " + ", ".join(requested))
    if args.validate_only:
        return

    sys.path.insert(0, str(EXPERIMENT_DIR))
    from generate_pipeline_feedback import create_mlx_generator

    generate = create_mlx_generator(args.model, args.max_new_tokens)
    system_prompt = args.prompt_file.read_text(encoding="utf-8")
    for key in requested:
        generate_pipeline(
            key=key,
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            dataset_by_uid=dataset_by_uid,
            system_prompt=system_prompt,
            generate=generate,
            restart=args.restart,
            max_records=args.max_records,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; progress is saved. Rerun to resume.")
        raise SystemExit(130)
