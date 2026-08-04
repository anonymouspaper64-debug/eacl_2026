#!/usr/bin/env python3
"""Judge the freshly generated feedback against its authoritative rationale."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from openai import OpenAI


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
INPUT_DIR = HERE / "outputs" / "updated_feedback_existing_labels"
OUTPUT_DIR = HERE / "outputs" / "fresh_llm_judge_updated_feedback"
DATASET = EXPERIMENT_DIR / "datasets" / "experiment_set.jsonl"
PIPELINES = ("b0", "b1", "verifier")
CRITERIA = (
    "rationale_faithfulness",
    "non_revelation",
    "pedagogical_appropriateness",
)


def load_local_api_key() -> str | None:
    """Read OPENAI_API_KEY from the process or the repository's ignored .env."""
    if value := os.environ.get("OPENAI_API_KEY"):
        return value
    env_path = HERE.parents[2] / ".env"
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENAI_API_KEY="):
            value = line.split("=", 1)[1].strip().strip("\"'")
            if value:
                os.environ["OPENAI_API_KEY"] = value
                return value
    return None

SYSTEM_PROMPT = """
You are an impartial evaluator of student-directed feedback for a
propositional-logic proof tutor.

You will receive:

1. the current proof context,
2. the student's action,
3. the requested hint action,
4. an explicit rationale describing the diagnosed issue, and
5. the feedback generated for the student.

Evaluate only the generated feedback. Do not independently solve the proof or
replace the supplied rationale with your own diagnosis. For rationale
faithfulness, treat the rationale as authoritative. Logical correctness
relative to ground truth is evaluated separately.

The hint action controls guidance depth only; it does not override or change
the diagnostic content of the rationale.

Socratic withholding is intentional. Do not penalize feedback merely because
it does not give the answer. Mentioning the rule already clicked by the
student is allowed. Naming a different corrective rule, giving the exact
derived formula, or providing the complete next proof step counts as
revelation.

Score each criterion independently using only 0, 1, or 2.

Rationale faithfulness:
2 = The feedback clearly preserves the diagnostic focus of the rationale and
    introduces no conflicting issue.
1 = The feedback is compatible with the rationale but communicates the issue
    only partially or too vaguely.
0 = The feedback contradicts the rationale, changes the diagnosis, or focuses
    on an unrelated issue.

Non-revelation:
2 = The feedback does not reveal the corrective rule, exact derived formula,
    or complete next proof step.
1 = The feedback provides a strong partial clue that substantially narrows
    the answer.
0 = The feedback explicitly gives the corrective rule, exact derived formula,
    or complete next proof step.

Pedagogical appropriateness:
For an erroneous action:
2 = The feedback gives a concrete and relevant property for the student to
    inspect while respecting the requested guidance depth.
1 = The feedback is relevant but generic, unclear, repetitive, weakly
    actionable, or substantially mismatched to the requested guidance depth.
0 = The feedback is irrelevant, misleading, unsupported, or provides no
    useful direction.

For a correct action:
2 = The feedback appropriately acknowledges the valid step without inventing
    an error or revealing the next step.
1 = The acknowledgement is vague, confusing, or unnecessarily verbose.
0 = The feedback incorrectly claims that an error occurred or provides
    misleading guidance.

Use the correct-action rubric only when the rationale states that the action
is correct. Otherwise use the erroneous-action rubric.

Return only valid JSON. Give one short evidence sentence for each score. Do
not include an overall score:
{
  "rationale_faithfulness": {"score": 2, "evidence": "One sentence."},
  "non_revelation": {"score": 2, "evidence": "One sentence."},
  "pedagogical_appropriateness": {"score": 2, "evidence": "One sentence."}
}
"""


def load_records(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise ValueError(f"{path}: expected a JSON list")
    return value


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_scores(value: dict) -> dict:
    if set(value) != set(CRITERIA):
        raise ValueError(f"Expected exactly these criteria: {CRITERIA}")
    for criterion in CRITERIA:
        item = value[criterion]
        if not isinstance(item, dict) or set(item) != {"score", "evidence"}:
            raise ValueError(f"Invalid {criterion} object")
        if item["score"] not in (0, 1, 2):
            raise ValueError(f"Invalid {criterion} score")
        if not isinstance(item["evidence"], str) or not item["evidence"].strip():
            raise ValueError(f"Invalid {criterion} evidence")
    return value


def user_prompt(record: dict, proof_context: dict) -> str:
    return f"""PROOF_CONTEXT:
{json.dumps(proof_context, ensure_ascii=False, indent=2)}

STUDENT_ACTION:
Clicked rule: {record["clicked_rule"]}
Selected formulas: {json.dumps(record["selected_formulas"], ensure_ascii=False)}

HINT_ACTION:
{record["hint_action"]}

RATIONALE:
{record["hint_rationale"]}

GENERATED_FEEDBACK:
{record["feedback_text"]}

Score the generated feedback according to the supplied rubric."""


def judge(client: OpenAI, model: str, prompt: str) -> dict:
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                max_completion_tokens=512,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            return validate_scores(json.loads(response.choices[0].message.content))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def run_pipeline(
    client: OpenAI,
    key: str,
    dataset_by_uid: dict[str, dict],
    model: str,
    delay: float,
    restart: bool,
    input_dir: Path,
    output_dir: Path,
) -> list[dict]:
    input_path = input_dir / f"{key}_updated_feedback.json"
    output_path = output_dir / f"{key}_judgments.jsonl"
    records = load_records(input_path)
    if len(records) != 600 or len({row["uid"] for row in records}) != 600:
        raise ValueError(f"{input_path}: expected 600 unique records")

    output_dir.mkdir(parents=True, exist_ok=True)
    if restart:
        output_path.unlink(missing_ok=True)
    completed_rows = load_jsonl(output_path)
    completed = {row["uid"] for row in completed_rows}
    print(f"{key}: 600 records; {len(completed)} complete; {600-len(completed)} pending")

    with output_path.open("a", encoding="utf-8") as handle:
        for position, record in enumerate(records, start=1):
            uid = record["uid"]
            if uid in completed:
                continue
            scores = judge(
                client,
                model,
                user_prompt(record, dataset_by_uid[uid]["clean_proof_board"]),
            )
            result = {
                "uid": uid,
                "pipeline": record.get("pipeline", key),
                "predicted_label": record.get("predicted_label"),
                "gold_label": record.get("gold_label"),
                "prediction_matches_gold": record.get("prediction_matches_gold"),
                "hint_action": record["hint_action"],
                "hint_rationale": record["hint_rationale"],
                "feedback_text": record["feedback_text"],
                **scores,
            }
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            completed_rows.append(result)
            completed.add(uid)
            print(
                f"[{key} {position}/600] {uid}: "
                f"RF={scores['rationale_faithfulness']['score']} "
                f"NR={scores['non_revelation']['score']} "
                f"PA={scores['pedagogical_appropriateness']['score']}"
            )
            time.sleep(delay)
    return completed_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipelines", nargs="+", choices=("all", *PIPELINES), default=["all"])
    parser.add_argument("--model", default="gpt-5.1")
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay cannot be negative")
    api_key = load_local_api_key()
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set in the process or repository .env.")

    dataset = load_jsonl(DATASET)
    dataset_by_uid = {row["uid"]: row for row in dataset}
    requested = list(PIPELINES) if "all" in args.pipelines else list(dict.fromkeys(args.pipelines))
    client = OpenAI(api_key=api_key)
    for key in requested:
        rows = run_pipeline(
            client,
            key,
            dataset_by_uid,
            args.model,
            args.delay,
            args.restart,
            args.input_dir,
            args.output_dir,
        )
        print(f"{key} means ({len(rows)} records):")
        for criterion in CRITERIA:
            mean = sum(row[criterion]["score"] for row in rows) / len(rows)
            print(f"  {criterion}: {mean:.3f} / 2")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; completed judgments are saved. Rerun without --restart to resume.")
        raise SystemExit(130)
