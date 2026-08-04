#!/usr/bin/env python3
"""Generate missing student-facing feedback for the three experiment pipelines.

The script performs only the feedback stage. It reuses each saved pipeline's
detected label, hint action, and hint rationale, so it does not rerun error
detection or rationale generation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = SCRIPT_DIR / "datasets" / "experiment_set.jsonl"
DEFAULT_RESPONSES_DIR = SCRIPT_DIR / "pipeline-responses"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "pipeline-responses-with-feedback"
DEFAULT_UNSLOTH_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
DEFAULT_MLX_MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"

FEEDBACK_PROMPT_TEMPLATE = """
You are a supportive, Socratic propositional logic tutor. Draft a short
response that guides the student toward understanding their attempted
proof step without revealing the solution.

Input provided:

CLEAN_PROOF_BOARD:
{clean_proof_board}

STUDENT_ACTION:
- Clicked rule: {clicked_rule}
- Selected formulas: {selected_formulas}

HINT_AGENT_OUTPUT:
- Action: {hint_action}
- Rationale: {rationale}

Guidelines:
1. Translate the supplied rationale into 2-3 sentences of
   student-directed guidance.
2. Preserve the issue described in the rationale. Do not introduce a
   different diagnosis.
3. Follow the supplied hint action:
   - HINT_MIN: ask the student to check how many formulas the clicked
     rule requires.
   - HINT_MED: guide the student to inspect whether the selected formulas
     match the structural pattern required by the clicked rule.
   - HINT_FULL: provide a clearer clue about the relevant structural
     issue without giving the answer.
4. You may mention the rule the student clicked.
5. Do not name a different rule that should be used, provide the exact
   formula to derive, or give the complete next proof step.
6. Refer to formulas and line numbers only when they are present in the
   input.
7. If the rationale indicates that the attempted step is correct, give
   one brief acknowledgement without suggesting an error or revealing
   the next step.
8. Do not mention error labels, hint-action names, JSON fields, the
   rationale, or internal pipeline components.

Return ONLY valid JSON in exactly this format:
{{
  "feedback_text": "Your student-directed feedback."
}}
"""


@dataclass(frozen=True)
class PipelineSpec:
    name: str
    input_filename: str
    output_filename: str
    detected_label_field: str


PIPELINES = {
    "prompt_only": PipelineSpec(
        name="prompt_only",
        input_filename="b0_no_message_bart.json",
        output_filename="b0_with_feedback.json",
        detected_label_field="b0_detected_error",
    ),
    "finetuned": PipelineSpec(
        name="finetuned",
        input_filename="b1_no_message_bart.json",
        output_filename="b1_with_feedback.json",
        detected_label_field="b1_detected_error",
    ),
    "symbolic": PipelineSpec(
        name="symbolic",
        input_filename="main_no_message_bart.json",
        output_filename="main_with_feedback.json",
        detected_label_field="label",
    ),
}


def load_json_or_jsonl(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        return json.load(handle)


def load_results_document(path: Path) -> tuple[Any, list[dict]]:
    document = load_json_or_jsonl(path)
    if isinstance(document, list):
        return document, document
    if isinstance(document, dict) and isinstance(document.get("results"), list):
        return document, document["results"]
    raise ValueError(f"{path} must be a JSON list or contain a 'results' list")


def load_dataset_by_uid(path: Path) -> dict[str, dict]:
    records = load_json_or_jsonl(path)
    if not isinstance(records, list):
        raise ValueError(f"{path} must contain a list of records")
    by_uid = {record["uid"]: record for record in records}
    if len(by_uid) != len(records):
        raise ValueError(f"{path} contains duplicate UIDs")
    return by_uid


def validate_pipeline_records(
    records: list[dict],
    dataset_by_uid: dict[str, dict],
    spec: PipelineSpec,
) -> None:
    if len(records) != 600:
        raise ValueError(
            f"{spec.name} has {len(records)} records; expected exactly 600"
        )

    uids = [record.get("uid") for record in records]
    if len(set(uids)) != len(uids):
        raise ValueError(f"{spec.name} contains duplicate UIDs")

    missing_dataset_uids = set(uids) - set(dataset_by_uid)
    if missing_dataset_uids:
        raise ValueError(
            f"{spec.name} has {len(missing_dataset_uids)} UIDs absent from dataset"
        )

    required = {
        "uid",
        "label",
        "clicked_rule",
        "selected_formulas",
        "hint_action",
        "hint_rationale",
        spec.detected_label_field,
    }
    for index, record in enumerate(records):
        missing = required - set(record)
        if missing:
            raise ValueError(
                f"{spec.name} record {index} is missing fields: {sorted(missing)}"
            )
        if not str(record["hint_rationale"]).strip():
            raise ValueError(
                f"{spec.name} record {record['uid']} has an empty hint_rationale"
            )


def build_feedback_user_prompt(
    record: dict,
    dataset_record: dict,
) -> str:
    return FEEDBACK_PROMPT_TEMPLATE.format(
        clean_proof_board=json.dumps(
            dataset_record["clean_proof_board"],
            ensure_ascii=False,
            indent=2,
        ),
        clicked_rule=record["clicked_rule"],
        selected_formulas=json.dumps(
            record["selected_formulas"],
            ensure_ascii=False,
        ),
        hint_action=record["hint_action"],
        rationale=record["hint_rationale"],
    )


def extract_json_object(text: str) -> dict | None:
    text = text.strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def normalize_feedback(raw_text: str) -> dict:
    parsed = extract_json_object(raw_text)
    if parsed:
        feedback = parsed.get("feedback_text")
        if isinstance(feedback, str) and feedback.strip():
            shown_rule = parsed.get("shown_rule_hint")
            return {
                "feedback_text": feedback.strip(),
                "shown_rule_hint": (
                    shown_rule.strip()
                    if isinstance(shown_rule, str) and shown_rule.strip()
                    else None
                ),
            }

    fallback = raw_text.strip()
    if not fallback:
        raise ValueError("Model returned an empty feedback response")
    return {"feedback_text": fallback, "shown_rule_hint": None}


def create_unsloth_generator(
    model_name: str,
    max_seq_length: int,
    max_new_tokens: int,
) -> Callable[[str, str], str]:
    try:
        import torch
        from unsloth import FastLanguageModel
    except ImportError as exc:
        raise RuntimeError(
            "Feedback generation requires torch and unsloth. "
            "Install the Colab/GPU dependencies before running."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU is available. This Llama 3.1 8B Unsloth pipeline "
            "is intended to run on a CUDA GPU."
        )

    print(f"Loading feedback model: {model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    model.eval()

    def generate(system_prompt: str, user_prompt: str) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
        attention_mask = torch.ones_like(inputs)

        with torch.inference_mode():
            output = model.generate(
                input_ids=inputs,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_tokens = output[0, inputs.shape[-1] :]
        return tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

    return generate


def create_mlx_generator(
    model_name: str,
    max_new_tokens: int,
) -> Callable[[str, str], str]:
    # MLX uses Transformers for tokenization only. Prevent Transformers from
    # importing an unrelated PyTorch installation whose distributed APIs may
    # be incompatible with its version.
    os.environ["USE_TORCH"] = "0"
    try:
        from mlx_lm import generate as mlx_generate
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler
    except ImportError as exc:
        raise RuntimeError(
            "MLX feedback generation requires mlx-lm. Install it with "
            "'python3 -m pip install mlx-lm'."
        ) from exc

    print(f"Loading MLX feedback model: {model_name}")
    model, tokenizer = load(model_name)
    sampler = make_sampler(temp=0.0)

    def generate(system_prompt: str, user_prompt: str) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return mlx_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_new_tokens,
            sampler=sampler,
            verbose=False,
        ).strip()

    return generate


def resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if sys.platform == "darwin":
        return "mlx"
    return "unsloth"


def create_generator(
    backend: str,
    model_name: str | None,
    max_seq_length: int,
    max_new_tokens: int,
) -> tuple[Callable[[str, str], str], str, str]:
    resolved_backend = resolve_backend(backend)
    if resolved_backend == "mlx":
        resolved_model = model_name or DEFAULT_MLX_MODEL
        return (
            create_mlx_generator(resolved_model, max_new_tokens),
            resolved_backend,
            resolved_model,
        )

    resolved_model = model_name or DEFAULT_UNSLOTH_MODEL
    return (
        create_unsloth_generator(
            resolved_model,
            max_seq_length,
            max_new_tokens,
        ),
        resolved_backend,
        resolved_model,
    )


def load_progress(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    progress: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}"
                ) from exc
            progress[record["uid"]] = record
    return progress


def append_progress(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_final_document(path: Path, original_document: Any, records: list[dict]) -> None:
    if isinstance(original_document, dict):
        final_document = dict(original_document)
        final_document["results"] = records
        final_document["feedback_generation"] = {
            "model": "Llama 3.1 8B Instruct",
            "records": len(records),
            "complete_feedback_records": sum(
                bool(record.get("feedback_text")) for record in records
            ),
        }
    else:
        final_document = records

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(final_document, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(path)


def generate_pipeline(
    spec: PipelineSpec,
    responses_dir: Path,
    output_dir: Path,
    dataset_by_uid: dict[str, dict],
    generate: Callable[[str, str], str],
    regenerate_all: bool,
    max_records: int | None,
) -> tuple[int, int]:
    input_path = responses_dir / spec.input_filename
    output_path = output_dir / spec.output_filename
    progress_path = output_dir / f".{spec.name}_feedback_progress.jsonl"

    original_document, original_records = load_results_document(input_path)
    validate_pipeline_records(original_records, dataset_by_uid, spec)
    progress = load_progress(progress_path)

    records_by_uid = {record["uid"]: dict(record) for record in original_records}
    for uid, saved in progress.items():
        if uid in records_by_uid:
            records_by_uid[uid].update(
                {
                    "feedback_text": saved["feedback_text"],
                    "shown_rule_hint": saved.get("shown_rule_hint"),
                }
            )

    generated_count = 0
    for position, original in enumerate(original_records, start=1):
        record = records_by_uid[original["uid"]]
        already_complete = bool(record.get("feedback_text"))
        generated_in_progress = record["uid"] in progress
        if already_complete and (not regenerate_all or generated_in_progress):
            continue
        if max_records is not None and generated_count >= max_records:
            break

        user_prompt = build_feedback_user_prompt(
            record,
            dataset_by_uid[record["uid"]],
        )
        raw = generate("", user_prompt)
        feedback = normalize_feedback(raw)
        checkpoint = {
            "uid": record["uid"],
            "feedback_text": feedback["feedback_text"],
            "shown_rule_hint": feedback["shown_rule_hint"],
        }
        append_progress(progress_path, checkpoint)
        record.update(feedback)
        progress[record["uid"]] = checkpoint
        generated_count += 1
        print(
            f"[{spec.name} {position}/600] {record['uid']}: "
            f"{feedback['feedback_text'][:100]}"
        )

    ordered_records = [records_by_uid[record["uid"]] for record in original_records]
    write_final_document(output_path, original_document, ordered_records)
    complete = sum(bool(record.get("feedback_text")) for record in ordered_records)
    print(f"{spec.name}: {complete}/600 feedback records → {output_path}")
    return generated_count, complete


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate only the missing feedback stage for the prompt-only, "
            "fine-tuned, and symbolic-verifier pipelines."
        )
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        choices=tuple(PIPELINES) + ("all",),
        default=["all"],
        help="Pipelines to process (default: all)",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--responses-dir", type=Path, default=DEFAULT_RESPONSES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--backend",
        choices=("auto", "mlx", "unsloth"),
        default="auto",
        help="Inference backend (default: auto; MLX on macOS, Unsloth elsewhere)",
    )
    parser.add_argument(
        "--model",
        help="Model repository or local path (defaults depend on backend)",
    )
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument(
        "--regenerate-all",
        action="store_true",
        help="Regenerate existing feedback as well as fill missing feedback",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        help="Generate at most this many new records per selected pipeline",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate inputs and report pending counts without loading a model",
    )
    return parser.parse_args()


def selected_pipeline_names(values: list[str]) -> list[str]:
    return list(PIPELINES) if "all" in values else list(dict.fromkeys(values))


def main() -> int:
    args = parse_args()
    dataset_by_uid = load_dataset_by_uid(args.dataset)
    names = selected_pipeline_names(args.pipelines)

    pending_total = 0
    for name in names:
        spec = PIPELINES[name]
        _, records = load_results_document(args.responses_dir / spec.input_filename)
        validate_pipeline_records(records, dataset_by_uid, spec)
        existing = sum(bool(record.get("feedback_text")) for record in records)
        pending = 600 if args.regenerate_all else 600 - existing
        pending_total += pending
        print(f"{name}: 600 valid records, {existing} existing, {pending} pending")

    if args.validate_only:
        print(f"Validation passed. Total generations required: {pending_total}")
        return 0

    if pending_total == 0:
        print("All selected records already contain feedback.")
        return 0

    generate, backend, model_name = create_generator(
        backend=args.backend,
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        max_new_tokens=args.max_new_tokens,
    )
    print(f"Using {backend} backend with {model_name}")

    for name in names:
        generate_pipeline(
            PIPELINES[name],
            args.responses_dir,
            args.output_dir,
            dataset_by_uid,
            generate,
            args.regenerate_all,
            args.max_records,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Progress is saved; rerun the same command to resume.")
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
