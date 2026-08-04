#!/usr/bin/env python3
"""Convert the stored PEFT Llama adapter to mlx-lm's LoRA layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--peft-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    peft_config = json.loads((args.peft_dir / "adapter_config.json").read_text())
    source = args.peft_dir / "adapter_model.safetensors"
    if not source.exists():
        raise FileNotFoundError(source)

    converted: dict[str, np.ndarray] = {}
    layers = set()
    with safe_open(source, framework="numpy") as handle:
        for old_name in handle.keys():
            if not old_name.startswith("base_model.model."):
                raise ValueError(f"Unexpected PEFT key: {old_name}")
            name = old_name.removeprefix("base_model.model.")
            name = name.replace(".lora_A.weight", ".lora_a")
            name = name.replace(".lora_B.weight", ".lora_b")
            if name == old_name:
                raise ValueError(f"Unrecognized LoRA tensor: {old_name}")
            tensor = handle.get_tensor(old_name)
            converted[name] = np.ascontiguousarray(tensor.T)
            if name.startswith("model.layers."):
                layers.add(int(name.split(".")[2]))

    rank = int(peft_config["r"])
    alpha = float(peft_config["lora_alpha"])
    attention_modules = {"q_proj", "k_proj", "v_proj", "o_proj"}
    mlp_modules = {"gate_proj", "up_proj", "down_proj"}
    target_modules = []
    for module in peft_config["target_modules"]:
        if module in attention_modules:
            target_modules.append(f"self_attn.{module}")
        elif module in mlp_modules:
            target_modules.append(f"mlp.{module}")
        else:
            raise ValueError(f"Unsupported Llama target module: {module}")
    mlx_config = {
        "fine_tune_type": "lora",
        "num_layers": max(layers) + 1,
        "lora_parameters": {
            "rank": rank,
            "dropout": float(peft_config.get("lora_dropout", 0.0)),
            "scale": alpha / rank,
            "keys": target_modules,
        },
        "source_format": "peft",
        "source_adapter": str(args.peft_dir),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_file(converted, args.output_dir / "adapters.safetensors")
    (args.output_dir / "adapter_config.json").write_text(
        json.dumps(mlx_config, indent=2) + "\n"
    )
    print(f"Converted {len(converted)} tensors into {args.output_dir}")
    print(f"Layers: {mlx_config['num_layers']}; rank: {rank}; scale: {alpha / rank}")


if __name__ == "__main__":
    main()
