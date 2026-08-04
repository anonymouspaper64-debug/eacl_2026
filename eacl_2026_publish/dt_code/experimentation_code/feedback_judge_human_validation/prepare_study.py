#!/usr/bin/env python3
"""Build a deterministic, stratified study from the completed feedback judges."""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RUN = EXP / "experiment_v2_runner"
FEEDBACK = RUN / "outputs" / "updated_feedback_existing_labels"
JUDGES = RUN / "outputs" / "updated_feedback_judges_2026-07-31-v1"
DATASET = EXP / "datasets" / "experiment_set.jsonl"
OUT = HERE / "public" / "study.json"
PRIVATE = HERE / "study_private_key.json"
VERSION = "feedback-judge-human-validation-v1"
SEED = "feedback-judge-validation-stratified-v1"
PIPELINES = ("b0", "b1", "verifier")
DIMS = ("rationale_faithfulness", "non_revelation", "pedagogical_appropriateness", "diagnostic_correctness")

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]

def item_id(pipeline: str, uid: str) -> str:
    return hashlib.sha256(f"{VERSION}:{pipeline}:{uid}".encode()).hexdigest()[:16]

def load_population() -> list[dict]:
    contexts = {r["uid"]: r for r in read_jsonl(DATASET)}
    rows = []
    for pipeline in PIPELINES:
        feedback = json.loads((FEEDBACK / f"{pipeline}_updated_feedback.json").read_text())
        quality = {r["uid"]: r for r in read_jsonl(JUDGES / "feedback_quality" / f"{pipeline}_judgments.jsonl")}
        diagnostic = {r["uid"]: r for r in read_jsonl(JUDGES / "diagnostic_accuracy" / f"{pipeline}_diagnostic.jsonl")}
        if not (len(feedback) == len(quality) == len(diagnostic) == 600):
            raise ValueError(f"Incomplete judge data for {pipeline}")
        for f in feedback:
            uid = f["uid"]
            q, d, context = quality[uid], diagnostic[uid], contexts[uid]
            scores = {name: int(q[name]["score"]) for name in DIMS[:3]}
            scores["diagnostic_correctness"] = int(d["diagnostic_correctness"]["score"])
            evidence = {name: q[name]["evidence"] for name in DIMS[:3]}
            evidence["diagnostic_correctness"] = d["diagnostic_correctness"]["evidence"]
            rows.append({
                "item_id": item_id(pipeline, uid), "uid": uid, "pipeline": pipeline,
                "gold_label": f["gold_label"], "predicted_label": f["predicted_label"],
                "prediction_matches_gold": bool(f["prediction_matches_gold"]),
                "problem_id": f["problem_id"], "clicked_rule": f["clicked_rule"],
                "selected_formulas": f["selected_formulas"], "hint_action": f["hint_action"],
                "rationale": f["hint_rationale"], "feedback": f["feedback_text"],
                "proof_board": context["clean_proof_board"], "judge_scores": scores,
                "judge_evidence": evidence,
            })
    return rows

def interleave(rows: list[dict], rng: random.Random) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["pipeline"], row["gold_label"])].append(row)
    for group in groups.values(): rng.shuffle(group)
    output, last = [], None
    while any(groups.values()):
        choices = [k for k,v in groups.items() if v and k != last]
        if not choices: choices = [k for k,v in groups.items() if v]
        key = min(choices, key=lambda k: (-len(groups[k]), rng.random()))
        output.append(groups[key].pop()); last = key
    return output

def choose(population: list[dict]) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    available = list(population)
    rng.shuffle(available)
    selected = set()

    def take(n_per_pipeline: int, phase: str) -> list[dict]:
        result = []
        for pipeline in PIPELINES:
            candidates = [r for r in available if r["pipeline"] == pipeline and r["item_id"] not in selected]
            # Round-robin strata: gold class, upstream match, and the 4-score signature.
            buckets = defaultdict(list)
            for row in candidates:
                sig = tuple(row["judge_scores"][d] for d in DIMS)
                buckets[(row["gold_label"], row["prediction_matches_gold"], sig)].append(row)
            for values in buckets.values(): rng.shuffle(values)
            picked = []
            while len(picked) < n_per_pipeline:
                live = [k for k,v in buckets.items() if v]
                key = min(live, key=lambda k: (sum(1 for x in picked if (x["gold_label"],x["prediction_matches_gold"],tuple(x["judge_scores"][d] for d in DIMS)) == k), -len(buckets[k]), rng.random()))
                picked.append(buckets[key].pop())
            result.extend(picked); selected.update(r["item_id"] for r in picked)
        return interleave(result, rng)

    # 18 training (6/system), 24 calibration (8/system), 75 main (25/system).
    return {"training": take(6, "training"), "calibration": take(8, "calibration"), "main": take(25, "main")}

def main() -> None:
    phases = choose(load_population())
    private = {r["item_id"]: {
        k: r[k] for k in ("uid", "pipeline", "gold_label", "predicted_label", "prediction_matches_gold", "judge_scores", "judge_evidence")
    } for rows in phases.values() for r in rows}
    visible = {}
    hidden = {"uid", "pipeline", "predicted_label", "prediction_matches_gold", "judge_scores", "judge_evidence"}
    for phase, rows in phases.items():
        visible[phase] = []
        for row in rows:
            item = {k: v for k, v in row.items() if k not in hidden}
            if phase in {"training", "calibration"}:
                item["reference_scores"] = row["judge_scores"]
                item["reference_evidence"] = row["judge_evidence"]
            visible[phase].append(item)
    payload = {"study_version": VERSION, "sample_seed": SEED, "dimensions": list(DIMS), **visible}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    PRIVATE.write_text(json.dumps({"study_version": VERSION, "items": private}, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}: " + ", ".join(f"{k}={len(v)}" for k,v in phases.items()))

if __name__ == "__main__": main()
