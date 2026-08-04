"""Evaluate generated feedback against verifier gold diagnoses.

This judge intentionally does not receive the pipeline-generated rationale,
hint action, or predicted label. It evaluates only whether the feedback's
implied diagnosis agrees with the gold label in experiment_set.jsonl.
"""

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

from openai import OpenAI


DIAGNOSTIC_ACCURACY_SYSTEM_PROMPT = """
You are evaluating student-directed feedback produced by a
propositional-logic proof tutor.

You will receive the proof context, the student's action, and the
generated feedback, along with the GOLD diagnosis: the true error class
for this action, determined by a formally verified symbolic checker.

Evaluate only whether the generated feedback's content is consistent
with the GOLD diagnosis. Do not evaluate fluency, tone, hint level,
Socratic style, or whether the feedback reveals the answer. Those are
scored elsewhere. Do not consult or infer from any rationale text. The
GOLD diagnosis supplied in the user prompt is authoritative; do not
replace it with your own diagnosis.

GOLD diagnosis definitions (use these exact meanings, not your own
judgment of the terms):

- correct: The student's action is valid; no error is present.

- wrong_arity: The student selected the wrong number of formulas for
  the clicked rule. This label takes priority over structural matching.

- antecedent_mismatch: The number of selected formulas is correct, but
  the complete selection does not match the clicked rule and does match
  at least one different rule in CONFUSION_RULES.

- wrong_rule: The number of selected formulas is correct, but the
  complete selection does not match the clicked rule and does not match
  any different rule in CONFUSION_RULES. The symbolic verifier's
  internal label "incorrect_rule" is mapped to "wrong_rule" in the
  experiment dataset.

CONFUSION_RULES contains exactly:
MP, MT, DS, HS, DeM, Impl, Equiv, Assoc, Dist, CP, CD, Contra.

Simp, Add, Conj, Com, and DN are not in CONFUSION_RULES. A selection
matching only one of those excluded alternatives does not make the GOLD
diagnosis antecedent_mismatch.

Score the following criterion using only 0, 1, or 2.

Diagnostic correctness

For an erroneous action (GOLD diagnosis is not "correct"):

2 = The feedback communicates a concrete diagnostic property specific
    to the GOLD class, as defined in the class-specific requirements
    below. Merely avoiding contradiction is not sufficient for 2.
1 = The feedback is compatible with GOLD but generic, vague, or
    diagnostically ambiguous. It may ask the student to check the rule,
    formulas, or structure without identifying the property that
    distinguishes the GOLD class.
0 = The feedback's content contradicts the GOLD diagnosis, points the
    student toward a different error class than GOLD, or treats a
    genuinely erroneous action as if it were correct.

Class-specific requirements for score 2:

- GOLD wrong_arity: The feedback must explicitly direct attention to
  the number of selected formulas, the number of premises/antecedents
  required by the clicked rule, or a concrete comparison between those
  counts. Discussing only structural fit or rule compatibility is not
  enough.

- GOLD antecedent_mismatch: The feedback must explicitly communicate
  that the complete selection does not fit the clicked rule and indicate
  that the selection corresponds to a different rule pattern or that
  the clicked-rule choice is the source of the mismatch. It need not
  name the alternative rule. Merely saying "check the structure" is not
  enough.

- GOLD wrong_rule: The feedback must explicitly communicate that the
  clicked rule is incompatible with the selected formulas and must not
  claim or imply that the complete selection fits a different rule in
  CONFUSION_RULES. Merely saying "check the formulas" is not enough.

For a correct action (GOLD diagnosis is "correct"):

2 = The feedback clearly acknowledges that the attempted step is valid
    or correct and does not invent an error.
1 = The feedback is ambiguous or unnecessarily hedged about whether the
    action was valid.
0 = The feedback asserts or implies that the correct action contains an
    error.

Important distinctions:

- Do not penalize the feedback for withholding the corrective rule,
  formula, or next step. Withholding is a separate concern and is not
  part of this score.
- Do not reward or penalize based on how the feedback is phrased
  (question versus statement, tone, or verbosity). Only the alignment
  between the feedback's implied diagnosis and GOLD matters.
- A Socratic question can receive 2, but only when the question names
  the concrete class-specific property above.
- If the feedback references a specific rule or structural issue that
  is different from the one implied by GOLD, this is a contradiction
  (score 0), even if the feedback is well-written and confident.
- If you are uncertain whether the feedback implies a specific
  diagnosis at all, prefer score 1 over guessing at 0 or 2.

Return only valid JSON in exactly this format:

{
  "diagnostic_correctness": {
    "score": 0,
    "evidence": "One short sentence explaining the score."
  }
}
"""

JUDGE_VERSION = "diagnostic-accuracy-v2-strict"
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = SCRIPT_DIR / "datasets" / "experiment_set.jsonl"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "diagnostic-judge-results"
DEFAULT_PIPELINES = (
    (
        "prompt_only",
        SCRIPT_DIR / "pipeline-responses-with-feedback" / "b0_with_feedback.json",
        "prompt_only_diagnostic.jsonl",
        "b0_detected_error",
    ),
    (
        "finetuned",
        SCRIPT_DIR / "pipeline-responses-with-feedback" / "b1_with_feedback.json",
        "finetuned_diagnostic.jsonl",
        "b1_detected_error",
    ),
    (
        "symbolic",
        SCRIPT_DIR / "pipeline-responses-with-feedback" / "main_with_feedback.json",
        "symbolic_diagnostic.jsonl",
        "label",
    ),
)
GOLD_LABELS = (
    "wrong_arity",
    "antecedent_mismatch",
    "wrong_rule",
    "correct",
)
FEEDBACK_FIELDS = ("feedback_text", "generated_feedback", "feedback")


def load_local_api_key() -> str | None:
    """Read OPENAI_API_KEY from the process or the repository's ignored .env."""
    if value := os.environ.get("OPENAI_API_KEY"):
        return value
    env_path = SCRIPT_DIR.parents[1] / ".env"
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("OPENAI_API_KEY="):
            value = line.split("=", 1)[1].strip().strip("\"'")
            if value:
                os.environ["OPENAI_API_KEY"] = value
                return value
    return None


def load_records(path: Path) -> list[dict]:
    with path.open() as f:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        return data["results"]
    raise ValueError(f"{path} must contain a JSON list or a 'results' list")


def load_gold_by_uid(path: Path) -> dict[str, dict]:
    records = load_records(path)
    gold_by_uid = {}
    for record in records:
        uid = record.get("uid")
        label = record.get("label")
        if not uid:
            raise ValueError(f"Gold record without uid in {path}")
        if uid in gold_by_uid:
            raise ValueError(f"Duplicate gold uid {uid} in {path}")
        if label not in GOLD_LABELS:
            raise ValueError(f"Unsupported gold label {label!r} for uid {uid}")
        if not record.get("clean_proof_board"):
            raise ValueError(f"Gold record {uid} has no clean_proof_board")
        gold_by_uid[uid] = record
    return gold_by_uid


def resolve_feedback(instance: dict) -> tuple[str, str | None]:
    for field in FEEDBACK_FIELDS:
        value = instance.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip(), field
    return "", None


def build_prompt(
    proof_context,
    clicked_rule: str,
    selected_formulas: list,
    gold_label: str,
    feedback_text: str,
) -> str:
    return f"""PROOF_CONTEXT:
{json.dumps(proof_context, ensure_ascii=False, indent=2)}

STUDENT_ACTION:
Clicked rule: {clicked_rule}
Selected formulas: {json.dumps(selected_formulas, ensure_ascii=False)}

GOLD_DIAGNOSIS:
{gold_label}

GENERATED_FEEDBACK:
{feedback_text}

Score only the diagnostic correctness of the generated feedback against
the supplied GOLD diagnosis."""


def validate_judgment(judgment: dict) -> dict:
    if set(judgment) != {"diagnostic_correctness"}:
        raise ValueError("Expected exactly the diagnostic_correctness criterion")
    result = judgment["diagnostic_correctness"]
    if not isinstance(result, dict) or set(result) != {"score", "evidence"}:
        raise ValueError(
            "diagnostic_correctness must contain exactly score and evidence"
        )
    if result["score"] not in (0, 1, 2):
        raise ValueError("diagnostic_correctness.score must be 0, 1, or 2")
    if not isinstance(result["evidence"], str) or not result["evidence"].strip():
        raise ValueError(
            "diagnostic_correctness.evidence must be a non-empty string"
        )
    return judgment


def judge_instance(
    client: OpenAI,
    model: str,
    proof_context,
    clicked_rule: str,
    selected_formulas: list,
    gold_label: str,
    feedback_text: str,
    retries: int = 3,
) -> dict:
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                max_completion_tokens=256,
                messages=[
                    {
                        "role": "system",
                        "content": DIAGNOSTIC_ACCURACY_SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": build_prompt(
                            proof_context,
                            clicked_rule,
                            selected_formulas,
                            gold_label,
                            feedback_text,
                        ),
                    },
                ],
            )
            raw = response.choices[0].message.content.strip()
            return validate_judgment(json.loads(raw))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Unreachable retry state")


def load_completed(path: Path) -> tuple[set[str], list[dict]]:
    if not path.exists():
        return set(), []

    records = []
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                validate_judgment(
                    {"diagnostic_correctness": record["diagnostic_correctness"]}
                )
                if not record.get("uid") or record.get("gold_label") not in GOLD_LABELS:
                    raise ValueError("missing uid or invalid gold_label")
                if record.get("judge_version") != JUDGE_VERSION:
                    raise ValueError(
                        f"result uses {record.get('judge_version')!r}, "
                        f"expected {JUDGE_VERSION!r}"
                    )
            except (json.JSONDecodeError, KeyError, ValueError) as exc:
                raise ValueError(
                    f"Invalid existing result at {path}:{line_number}: {exc}"
                ) from exc
            records.append(record)

    uids = [record["uid"] for record in records]
    if len(uids) != len(set(uids)):
        raise ValueError(f"Duplicate completed UIDs in {path}")
    return set(uids), records


def enrich_completed_predictions(
    path: Path,
    records: list[dict],
    instances_by_uid: dict[str, dict],
    prediction_field: str,
) -> None:
    """Backfill prediction metadata into results created by an older run."""
    changed = False
    for record in records:
        instance = instances_by_uid.get(record["uid"], {})
        prediction = instance.get(prediction_field)
        expected = {
            "baseline_prediction_field": prediction_field,
            "baseline_prediction": prediction,
            "prediction_matches_gold": (
                prediction == record["gold_label"] if prediction is not None else None
            ),
        }
        for key, value in expected.items():
            if record.get(key) != value:
                record[key] = value
                changed = True

    if not changed:
        return

    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)
    print(f"Backfilled baseline predictions in {path.name}.")


def print_summary(records: list[dict]) -> None:
    if not records:
        print("No completed diagnostic judgments; summary unavailable.")
        return

    scores = [
        record["diagnostic_correctness"]["score"] for record in records
    ]
    print(f"Overall mean: {sum(scores) / len(scores):.3f} / 2")

    by_label = defaultdict(list)
    for record in records:
        by_label[record["gold_label"]].append(
            record["diagnostic_correctness"]["score"]
        )
    print("Mean by GOLD label:")
    for label in GOLD_LABELS:
        values = by_label[label]
        if values:
            print(f"  {label}: {sum(values) / len(values):.3f} / 2 (n={len(values)})")

    counts = Counter(scores)
    print("Score distribution:")
    for score in (0, 1, 2):
        count = counts[score]
        print(f"  {score}: {count} ({count / len(scores):.1%})")

    known_predictions = [
        record
        for record in records
        if record.get("prediction_matches_gold") is not None
    ]
    if known_predictions:
        matches = sum(
            record["prediction_matches_gold"] for record in known_predictions
        )
        print(
            f"Baseline label accuracy: {matches}/{len(known_predictions)} "
            f"({matches / len(known_predictions):.1%})"
        )
        for match_value, description in (
            (True, "prediction matched GOLD"),
            (False, "prediction differed from GOLD"),
        ):
            subset = [
                record["diagnostic_correctness"]["score"]
                for record in known_predictions
                if record["prediction_matches_gold"] is match_value
            ]
            if subset:
                print(
                    f"  Mean DC when {description}: "
                    f"{sum(subset) / len(subset):.3f} / 2 (n={len(subset)})"
                )


def evaluate_pipeline(
    client: OpenAI,
    pipeline_name: str,
    input_path: Path,
    output_path: Path,
    gold_by_uid: dict[str, dict],
    prediction_field: str,
    model: str,
    delay: float,
    restart: bool,
) -> tuple[int, int, int]:
    instances = load_records(input_path)
    if len(instances) != len({record.get("uid") for record in instances}):
        raise ValueError(f"{input_path} contains missing or duplicate UIDs")

    missing_gold = [
        record.get("uid") for record in instances if record.get("uid") not in gold_by_uid
    ]
    if missing_gold:
        raise ValueError(
            f"{input_path} has {len(missing_gold)} UIDs missing from the gold dataset"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if restart:
        completed_uids, completed_records = set(), []
        mode = "w"
    else:
        completed_uids, completed_records = load_completed(output_path)
        mode = "a"
        enrich_completed_predictions(
            output_path,
            completed_records,
            {record["uid"]: record for record in instances},
            prediction_field,
        )

    print(f"\nPipeline: {pipeline_name}")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(
        f"Instances: {len(instances)}; already completed: {len(completed_uids)}; "
        f"pending: {len(instances) - len(completed_uids)}"
    )

    skipped = 0
    errors = 0
    with output_path.open(mode) as out_f:
        for index, instance in enumerate(instances, start=1):
            uid = instance["uid"]
            if uid in completed_uids:
                continue

            gold = gold_by_uid[uid]
            baseline_prediction = instance.get(prediction_field)
            prediction_matches_gold = (
                baseline_prediction == gold["label"]
                if baseline_prediction is not None
                else None
            )
            feedback_text, feedback_source = resolve_feedback(instance)
            if not feedback_text:
                print(f"[{index}/{len(instances)}] {uid}: skipped, no feedback")
                skipped += 1
                continue

            try:
                judgment = judge_instance(
                    client=client,
                    model=model,
                    proof_context=gold["clean_proof_board"],
                    clicked_rule=gold.get(
                        "clicked_rule", instance.get("clicked_rule", "Unknown")
                    ),
                    selected_formulas=gold.get(
                        "selected_formulas", instance.get("selected_formulas", [])
                    ),
                    gold_label=gold["label"],
                    feedback_text=feedback_text,
                )
                record = {
                    "uid": uid,
                    "pipeline": pipeline_name,
                    "judge_version": JUDGE_VERSION,
                    "gold_label": gold["label"],
                    "gold_primary_error_raw": gold.get("primary_error_raw"),
                    "baseline_prediction_field": prediction_field,
                    "baseline_prediction": baseline_prediction,
                    "prediction_matches_gold": prediction_matches_gold,
                    "clicked_rule": gold.get("clicked_rule", "Unknown"),
                    "selected_formulas": gold.get("selected_formulas", []),
                    "feedback_text": feedback_text,
                    "feedback_source": feedback_source,
                    **judgment,
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                completed_records.append(record)
                completed_uids.add(uid)
                score = judgment["diagnostic_correctness"]["score"]
                match_text = (
                    "YES"
                    if prediction_matches_gold is True
                    else "NO"
                    if prediction_matches_gold is False
                    else "UNKNOWN"
                )
                print(
                    f"[{index}/{len(instances)}] {uid}: "
                    f"GOLD={gold['label']} "
                    f"PRED={baseline_prediction or 'missing'} "
                    f"MATCH={match_text} DC={score}"
                )
            except Exception as exc:
                errors += 1
                print(f"[{index}/{len(instances)}] {uid}: ERROR - {exc}")

            time.sleep(delay)

    print(
        f"Completed: {len(completed_records)} / {len(instances)}; "
        f"skipped this run: {skipped}; errors this run: {errors}"
    )
    print_summary(completed_records)
    return len(completed_records), skipped, errors


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Judge feedback diagnostic accuracy against verifier gold labels."
    )
    parser.add_argument(
        "--all-pipelines",
        action="store_true",
        help="Evaluate prompt-only, fine-tuned, and symbolic pipelines",
    )
    parser.add_argument("--input", help="Evaluate one feedback JSON file")
    parser.add_argument("--output", help="Output JSONL for a single input")
    parser.add_argument(
        "--pipeline-name",
        default="custom",
        help="Pipeline name stored with a single-input run",
    )
    parser.add_argument(
        "--prediction-field",
        help=(
            "Prediction field for a single-input run "
            "(for example b0_detected_error)"
        ),
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help=f"Gold dataset (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Output directory for all pipelines (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--model",
        default="gpt-5.1",
        help="OpenAI judge model (default: gpt-5.1)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="Seconds between API calls (default: 0.5)",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Overwrite prior output instead of resuming",
    )
    args = parser.parse_args()

    if args.delay < 0:
        parser.error("--delay cannot be negative")
    if args.all_pipelines and (args.input or args.output):
        parser.error("--input/--output cannot be combined with --all-pipelines")
    if not args.all_pipelines and not (args.input and args.output):
        parser.error("use --all-pipelines or provide both --input and --output")

    api_key = load_local_api_key()
    if not api_key:
        raise SystemExit(
            "OPENAI_API_KEY is not set in the process or repository .env."
        )

    gold_by_uid = load_gold_by_uid(Path(args.dataset))
    client = OpenAI(api_key=api_key)

    if args.all_pipelines:
        output_dir = Path(args.output_dir)
        totals = [0, 0, 0]
        for (
            pipeline_name,
            input_path,
            output_filename,
            prediction_field,
        ) in DEFAULT_PIPELINES:
            result = evaluate_pipeline(
                client=client,
                pipeline_name=pipeline_name,
                input_path=input_path,
                output_path=output_dir / output_filename,
                gold_by_uid=gold_by_uid,
                prediction_field=prediction_field,
                model=args.model,
                delay=args.delay,
                restart=args.restart,
            )
            totals = [left + right for left, right in zip(totals, result)]
        print(
            f"\nAll pipelines finished. Completed: {totals[0]} / 1800; "
            f"skipped this run: {totals[1]}; errors this run: {totals[2]}"
        )
        return

    evaluate_pipeline(
        client=client,
        pipeline_name=args.pipeline_name,
        input_path=Path(args.input),
        output_path=Path(args.output),
        gold_by_uid=gold_by_uid,
        prediction_field=args.prediction_field or "label",
        model=args.model,
        delay=args.delay,
        restart=args.restart,
    )


if __name__ == "__main__":
    main()
