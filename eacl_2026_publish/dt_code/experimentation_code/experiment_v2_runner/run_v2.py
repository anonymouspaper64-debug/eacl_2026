#!/usr/bin/env python3
"""Resumable top-level controller for the version-2 experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
DATASET_DIR = EXPERIMENT_DIR / "experiment_dataset_v2"
DATASET = DATASET_DIR / "experiment_set_v2.jsonl"
OUTPUTS = HERE / "outputs"
ADAPTER_SOURCE = EXPERIMENT_DIR / "llama8b_error_classifier_v4" / "final"
ADAPTER_MLX = HERE / "mlx_finetuned_adapter"
BASE_MODEL = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
EXPECTED = {"wrong_arity": 150, "antecedent_mismatch": 150,
            "wrong_rule": 150, "correct": 150}


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset() -> None:
    records = [
        json.loads(line) for line in DATASET.read_text().splitlines() if line.strip()
    ]
    labels: dict[str, int] = {}
    uids = set()
    for record in records:
        uids.add(record["uid"])
        labels[record["label"]] = labels.get(record["label"], 0) + 1
    if len(records) != 600 or len(uids) != 600 or labels != EXPECTED:
        raise ValueError(
            f"Invalid v2 dataset: rows={len(records)}, UIDs={len(uids)}, labels={labels}"
        )


def write_manifest(args: argparse.Namespace) -> None:
    manifest = {
        "experiment": "v2-fresh-run",
        "dataset": str(DATASET),
        "dataset_sha256": sha256(DATASET),
        "base_model": BASE_MODEL,
        "finetuned_adapter_source": str(ADAPTER_SOURCE),
        "temperatures": {
            "error_identification": args.error_temperature,
            "rationale": args.rationale_temperature,
            "feedback": args.feedback_temperature,
        },
        "policy": "No v1 generated labels, rationales, feedback, or judgments reused.",
    }
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and run the fresh version-2 experiment sequentially."
    )
    parser.add_argument(
        "--stage",
        choices=(
            "preflight",
            "validate-adapter",
            "validate-peft-mps",
            "generate",
            "feedback",
            "compare",
            "all",
        ),
        default="preflight",
    )
    parser.add_argument("--error-temperature", type=float, default=0.0)
    parser.add_argument("--rationale-temperature", type=float, default=0.0)
    parser.add_argument("--feedback-temperature", type=float, default=0.1)
    args = parser.parse_args()

    run([sys.executable, str(DATASET_DIR / "build_experiment_v2.py")])
    validate_dataset()
    write_manifest(args)

    if args.stage == "validate-peft-mps":
        run([sys.executable, str(HERE / "validate_peft_mps.py")])
        return

    run(
        [
            sys.executable,
            str(HERE / "convert_peft_adapter_to_mlx.py"),
            "--peft-dir",
            str(ADAPTER_SOURCE),
            "--output-dir",
            str(ADAPTER_MLX),
        ]
    )

    if args.stage == "preflight":
        print("Dataset and adapter conversion passed.")
        print(
            "Generation remains locked until prompts/b0_original.txt, "
            "prompts/original_training.txt, and "
            "prompts/hint_rationale.txt are finalized."
        )
        return

    if args.stage == "validate-adapter":
        run(
            [
                sys.executable,
                str(HERE / "validate_mlx_adapter.py"),
                "--adapter-path",
                str(ADAPTER_MLX),
            ]
        )
        return

    required_prompts = (
        HERE / "prompts" / "b0_original.txt",
        HERE / "prompts" / "original_training.txt",
        HERE / "prompts" / "hint_rationale.txt",
        HERE / "prompts" / "feedback.txt",
    )
    missing = [str(path) for path in required_prompts if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Refusing to start an experimental run with missing prompts: "
            + ", ".join(missing)
        )

    generator = HERE / "generate_v2.py"
    if not generator.exists():
        raise RuntimeError(
            "The generation engine is not finalized. Do not run thousands of "
            "generations until the two experimental prompts are approved."
        )

    run(
        [
            sys.executable,
            str(generator),
            "--dataset",
            str(DATASET),
            "--output-dir",
            str(OUTPUTS),
            "--base-model",
            BASE_MODEL,
            "--adapter-path",
            str(ADAPTER_MLX),
            "--stage",
            args.stage,
        ]
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; completed JSONL checkpoints are preserved.")
        raise SystemExit(130)
