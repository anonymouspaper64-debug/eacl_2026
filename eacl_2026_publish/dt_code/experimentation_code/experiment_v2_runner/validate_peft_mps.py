#!/usr/bin/env python3
"""Validate the unchanged PEFT adapter on Apple MPS."""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
CHECKPOINT = EXPERIMENT_DIR / "llama8b_error_classifier_v4" / "final"
NOTEBOOK = EXPERIMENT_DIR / "Experimentation (8).ipynb"
OLD_DATASET = EXPERIMENT_DIR / "datasets" / "experiment_set.jsonl"
EXPECTED = (
    EXPERIMENT_DIR / "llama8b_error_classifier_v4" / "eval_results_expset.json"
)
LABELS = {"wrong_arity", "antecedent_mismatch", "wrong_rule", "correct"}


def legacy_prompt() -> str:
    notebook = json.loads(NOTEBOOK.read_text())
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if "B1_SYSTEM_PROMPT =" not in source:
            continue
        tree = ast.parse(source)
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if any(
                isinstance(target, ast.Name) and target.id == "B1_SYSTEM_PROMPT"
                for target in node.targets
            ):
                if isinstance(node.value, ast.Constant):
                    return node.value.value
    raise ValueError("Could not recover the original B1 prompt")


def parse_label(text: str) -> str:
    for token in re.findall(r"[a-z_]+", text.lower()):
        if token in LABELS:
            return token
    return "parse_failure"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        default="meta-llama/Llama-3.1-8B-Instruct",
    )
    parser.add_argument("--per-class", type=int, default=4)
    parser.add_argument("--minimum-agreement", type=float, default=0.90)
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available in this environment")

    records = [
        json.loads(line) for line in OLD_DATASET.read_text().splitlines() if line.strip()
    ]
    references = {
        row["uid"]: row["pred_label"] for row in json.loads(EXPECTED.read_text())
    }
    buckets = defaultdict(list)
    for record in records:
        buckets[record["label"]].append(record)
    sample = [
        record
        for label in sorted(LABELS)
        for record in sorted(buckets[label], key=lambda row: row["uid"])[: args.per_class]
    ]

    print(f"Loading base model on CPU first: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    print(f"Attaching unchanged PEFT adapter: {CHECKPOINT}")
    model = PeftModel.from_pretrained(model, CHECKPOINT)
    print("Moving the base model and adapter to Apple MPS...")
    model = model.to("mps")
    model.eval()

    system = legacy_prompt()
    results = []
    matches = 0
    for index, record in enumerate(sample, start=1):
        user = (
            "CLEAN_PROOF_BOARD:\n"
            + json.dumps(record["clean_proof_board"], indent=2)
            + "\n\nSTUDENT_ACTION:\n"
            + f"  clicked_rule: {record['clicked_rule']}\n"
            + f"  selected_formulas: {json.dumps(record['selected_formulas'])}"
        )
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to("mps") for key, value in inputs.items()}
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        raw = tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        prediction = parse_label(raw)
        reference = references[record["uid"]]
        match = prediction == reference
        matches += match
        results.append(
            {
                "uid": record["uid"],
                "reference_prediction": reference,
                "mps_prediction": prediction,
                "match": match,
                "raw": raw,
            }
        )
        print(
            f"[{index}/{len(sample)}] {record['uid']}: "
            f"saved={reference} mps={prediction} {'MATCH' if match else 'DIFF'}"
        )

    agreement = matches / len(results)
    report = {
        "base_model": args.base_model,
        "adapter": str(CHECKPOINT),
        "n": len(results),
        "matches": matches,
        "agreement": agreement,
        "rows": results,
    }
    output = HERE / "outputs" / "peft_mps_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Agreement: {matches}/{len(results)} ({agreement:.1%})")
    print(f"Report: {output}")
    if agreement < args.minimum_agreement:
        raise SystemExit(
            f"PEFT/MPS validation failed: {agreement:.1%} < "
            f"{args.minimum_agreement:.1%}"
        )


if __name__ == "__main__":
    main()
