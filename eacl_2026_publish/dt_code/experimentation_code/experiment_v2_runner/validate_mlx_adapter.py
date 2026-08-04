#!/usr/bin/env python3
"""Behaviorally validate the converted MLX adapter against saved B1 outputs."""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
NOTEBOOK = EXPERIMENT_DIR / "Experimentation (8).ipynb"
OLD_DATASET = EXPERIMENT_DIR / "datasets" / "experiment_set.jsonl"
EXPECTED = (
    EXPERIMENT_DIR
    / "llama8b_error_classifier_v4"
    / "eval_results_expset.json"
)
CHECKPOINT_DIR = EXPERIMENT_DIR / "llama8b_error_classifier_v4" / "final"
LABELS = {"wrong_arity", "antecedent_mismatch", "wrong_rule", "correct"}


def extract_legacy_prompt() -> str:
    notebook = json.loads(NOTEBOOK.read_text())
    for cell in notebook["cells"]:
        source = "".join(cell.get("source", []))
        if "B1_SYSTEM_PROMPT =" not in source:
            continue
        tree = ast.parse(source)
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "B1_SYSTEM_PROMPT"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Constant)
            ):
                return node.value.value
    raise ValueError("Could not recover B1_SYSTEM_PROMPT from notebook")


def parse_label(text: str) -> str:
    for token in re.findall(r"[a-z_]+", text.lower()):
        if token in LABELS:
            return token
    return "parse_failure"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="mlx-community/Meta-Llama-3.1-8B-Instruct-4bit",
    )
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=4)
    parser.add_argument("--minimum-agreement", type=float, default=0.90)
    args = parser.parse_args()

    from mlx_lm import generate, load
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    records = [
        json.loads(line) for line in OLD_DATASET.read_text().splitlines() if line.strip()
    ]
    expected = {row["uid"]: row["pred_label"] for row in json.loads(EXPECTED.read_text())}
    buckets = defaultdict(list)
    for record in records:
        buckets[record["label"]].append(record)
    sample = [
        record
        for label in sorted(LABELS)
        for record in sorted(buckets[label], key=lambda row: row["uid"])[: args.per_class]
    ]

    system_prompt = extract_legacy_prompt()
    checkpoint_chat_template = (CHECKPOINT_DIR / "chat_template.jinja").read_text()
    model, _ = load(args.model, adapter_path=str(args.adapter_path))
    tokenizer = load_tokenizer(CHECKPOINT_DIR)
    loaded_lora_modules = [
        name
        for name, module in model.named_modules()
        if hasattr(module, "lora_a") and hasattr(module, "lora_b")
    ]
    if len(loaded_lora_modules) != 224:
        raise RuntimeError(
            "Converted adapter did not attach to all expected model modules: "
            f"found {len(loaded_lora_modules)}, expected 224"
        )
    print(f"Verified {len(loaded_lora_modules)} attached LoRA modules")
    matches = 0
    rows = []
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
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
            tokenize=False,
            add_generation_prompt=True,
            chat_template=checkpoint_chat_template,
        )
        raw = generate(model, tokenizer, prompt=prompt, max_tokens=12, verbose=False)
        prediction = parse_label(raw)
        reference = expected[record["uid"]]
        match = prediction == reference
        matches += match
        rows.append(
            {
                "uid": record["uid"],
                "reference_prediction": reference,
                "mlx_prediction": prediction,
                "match": match,
                "raw": raw,
            }
        )
        print(
            f"[{index}/{len(sample)}] {record['uid']}: "
            f"saved={reference} mlx={prediction} {'MATCH' if match else 'DIFF'}"
        )

    agreement = matches / len(rows)
    report = {"n": len(rows), "matches": matches, "agreement": agreement, "rows": rows}
    output = HERE / "outputs" / "adapter_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Agreement: {matches}/{len(rows)} ({agreement:.1%})")
    print(f"Report: {output}")
    if agreement < args.minimum_agreement:
        raise SystemExit(
            f"Adapter validation failed: {agreement:.1%} < "
            f"{args.minimum_agreement:.1%}"
        )


if __name__ == "__main__":
    main()
