#!/usr/bin/env python3
"""Generate one pipeline's v2 error labels with per-record checkpoints."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
DEFAULT_DATASET = (
    EXPERIMENT_DIR / "experiment_dataset_v2" / "experiment_set_v2.jsonl"
)
B0_PROMPT = HERE / "prompts" / "b0_original.txt"
B1_PROMPT = HERE / "prompts" / "original_training.txt"
OUTPUT_DIR = HERE / "outputs" / "error_labels"
MLX_MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER = EXPERIMENT_DIR / "llama8b_error_classifier_v4" / "final"
LABELS = {"wrong_arity", "antecedent_mismatch", "wrong_rule", "correct"}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_label(raw: str) -> str:
    try:
        value = json.loads(raw)
        if isinstance(value, dict) and value.get("label") in LABELS:
            return value["label"]
    except json.JSONDecodeError:
        pass
    found = [token for token in re.findall(r"[a-z_]+", raw.lower()) if token in LABELS]
    return found[0] if found else "parse_failure"


def user_prompt(record: dict) -> str:
    return (
        "CLEAN_PROOF_BOARD:\n"
        + json.dumps(record["clean_proof_board"], ensure_ascii=False, indent=2)
        + "\n\nSTUDENT_ACTION:\n"
        + f"Clicked rule: {record['clicked_rule']}\n"
        + "Selected formulas: "
        + json.dumps(record["selected_formulas"], ensure_ascii=False)
    )


def mlx_generator(system: str):
    import sys

    sys.path.insert(0, str(EXPERIMENT_DIR))
    from generate_pipeline_feedback import create_mlx_generator

    generate = create_mlx_generator(MLX_MODEL, max_new_tokens=32)
    return lambda record: generate(system, user_prompt(record))


def mps_generator(system: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {HF_MODEL} on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL, dtype=torch.float16, low_cpu_mem_usage=True
    )
    print(f"Attaching unchanged adapter: {ADAPTER}")
    model = PeftModel.from_pretrained(model, ADAPTER)
    print("Moving model to MPS...")
    model = model.to("mps").eval()

    def generate(record: dict) -> str:
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt(record)},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(prompt, return_tensors="pt")
        encoded = {key: value.to("mps") for key, value in encoded.items()}
        with torch.inference_mode():
            output = model.generate(
                **encoded,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            output[0, encoded["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()

    return generate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipeline",
        required=True,
        choices=("prompt_only", "finetuned", "symbolic"),
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument(
        "--uids-file",
        type=Path,
        help="Optional JSON list restricting generation to a fixed ablation sample",
    )
    parser.add_argument(
        "--run-name",
        help="Output/checkpoint name; defaults to the pipeline name",
    )
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()

    records = load_jsonl(args.dataset)
    if len(records) != 600 or len({row["uid"] for row in records}) != 600:
        raise ValueError("Dataset must contain exactly 600 unique records")
    if args.uids_file:
        selected_uids = json.loads(args.uids_file.read_text())
        if len(selected_uids) != len(set(selected_uids)):
            raise ValueError("UID sample contains duplicates")
        by_uid = {row["uid"]: row for row in records}
        missing = set(selected_uids).difference(by_uid)
        if missing:
            raise ValueError(f"UID sample contains unknown UIDs: {sorted(missing)[:5]}")
        records = [by_uid[uid] for uid in selected_uids]
    prompt_path = args.prompt_file
    if prompt_path is None:
        prompt_path = B0_PROMPT if args.pipeline == "prompt_only" else B1_PROMPT
    system = prompt_path.read_text()
    run_name = args.run_name or args.pipeline
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    progress_path = OUTPUT_DIR / f".{run_name}_progress.jsonl"
    final_path = OUTPUT_DIR / f"{run_name}.json"
    if args.restart:
        progress_path.unlink(missing_ok=True)

    completed = {}
    if progress_path.exists():
        for row in load_jsonl(progress_path):
            completed[row["uid"]] = row
    total = len(records)
    print(f"{run_name}: {len(completed)}/{total} already complete")

    if args.pipeline == "symbolic":
        generate = None
    elif args.pipeline == "prompt_only":
        generate = mlx_generator(system)
    else:
        generate = mps_generator(system)

    generated = 0
    with progress_path.open("a", encoding="utf-8") as progress:
        for position, record in enumerate(records, start=1):
            if record["uid"] in completed:
                continue
            if args.max_records is not None and generated >= args.max_records:
                break
            if args.pipeline == "symbolic":
                raw = json.dumps({"label": record["label"]})
                prediction = record["label"]
            else:
                raw = generate(record)
                prediction = parse_label(raw)
            result = {
                "uid": record["uid"],
                "pipeline": args.pipeline,
                "gold_label": record["label"],
                "predicted_label": prediction,
                "valid_prediction": prediction in LABELS,
                "raw_response": raw,
            }
            progress.write(json.dumps(result, ensure_ascii=False) + "\n")
            progress.flush()
            completed[record["uid"]] = result
            generated += 1
            print(
                f"[{position}/{total}] {record['uid']}: "
                f"GOLD={record['label']} PRED={prediction}"
            )

    ordered = [completed[row["uid"]] for row in records if row["uid"] in completed]
    final_path.write_text(json.dumps(ordered, indent=2) + "\n")
    print(f"Saved {len(ordered)}/{total} records to {final_path}")
    if len(ordered) == total and any(not row["valid_prediction"] for row in ordered):
        raise ValueError("Completed output contains parse failures")


if __name__ == "__main__":
    main()
