#!/usr/bin/env python3
"""Create fixed 80-item sample and recover the exact training prompt."""

import ast
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "experiment_dataset_v2" / "experiment_set_v2.jsonl"
NOTEBOOK = EXP / "Experimentation (8).ipynb"

rows = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
buckets = defaultdict(list)
for row in rows:
    buckets[row["label"]].append(row)
labels = ("wrong_arity", "antecedent_mismatch", "wrong_rule", "correct")
uids = [
    row["uid"]
    for label in labels
    for row in sorted(buckets[label], key=lambda item: item["uid"])[:20]
]
(HERE / "prompt_ablation_uids.json").write_text(json.dumps(uids, indent=2) + "\n")

notebook = json.loads(NOTEBOOK.read_text())
prompt = None
for cell in notebook["cells"]:
    source = "".join(cell.get("source", []))
    if "B1_SYSTEM_PROMPT =" not in source:
        continue
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "B1_SYSTEM_PROMPT"
            for target in node.targets
        ):
            if isinstance(node.value, ast.Constant):
                prompt = node.value.value
                break
    if prompt:
        break
if not prompt:
    raise RuntimeError("Original B1 training prompt not found")
(HERE / "prompts" / "original_training.txt").write_text(prompt + "\n")
print("Prepared 80 UIDs: 20 per gold class")
print("Recovered exact original training prompt")
