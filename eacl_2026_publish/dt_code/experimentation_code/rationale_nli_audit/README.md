# Rationale-label NLI audit

This directory is an isolated evaluation package. It does not import from or
modify the existing pipeline, judge, annotation app, or notebooks.

Its narrow research question is:

> Which diagnostic class or classes does a generated rationale explicitly
> communicate?

BART-MNLI receives only the rationale and fixed natural-language hypotheses.
It never receives the proof board, clicked rule, selected formulas, predicted
label, or gold label as model input. Predicted and gold labels are used only
after inference to calculate agreement.

Before inference, the scorer fails fast unless every pipeline input contains
exactly 600 unique UIDs with exactly 150 gold instances in each of the four
categories.

## Files

- `config.py`: versioned pipeline paths, labels, and canonical hypotheses.
- `score_rationales.py`: score all four hypotheses for all three baselines.
- `prepare_human_sample.py`: create a blinded, stratified human-validation CSV.
- `compare_human_annotations.py`: compute agreement and list disagreements.
- `report_direct.py`: direct zero-shot NLI agreement, requiring no fitted
  threshold or human calibration.
- `calibrate_and_report.py`: optional threshold calibration when human
  annotations are available.
- `requirements.txt`: standalone dependencies.

Generated files are written under `outputs/`, which is ignored by Git.

## 1. Install dependencies

From the repository root:

```bash
python3 -m venv .venv-rationale-nli
source .venv-rationale-nli/bin/activate
python3 -m pip install -r \
  dt_code/experimentation_code/rationale_nli_audit/requirements.txt
```

## 2. Score every rationale

```bash
python3 dt_code/experimentation_code/rationale_nli_audit/score_rationales.py \
  --all-pipelines
```

This produces:

```text
outputs/prompt_only_nli.jsonl
outputs/finetuned_nli.jsonl
outputs/symbolic_nli.jsonl
outputs/nli_summary.json
```

Every output record contains all four entailment, neutral, and contradiction
probabilities.

## 3. Produce the max-template and four-way report

```bash
python3 dt_code/experimentation_code/rationale_nli_audit/report_direct.py
```

This reports two pre-specified aggregations over five hypotheses per class:

- the original notebook method, which takes the maximum three-way entailment
  probability per class and then applies class argmax;
- a four-way zero-shot score, which takes the maximum entailment logit per
  class, applies softmax across the four classes, and then applies argmax.

Both report rationale agreement with the pipeline's predicted label and with
symbolic gold. Results are written to
`outputs/max_and_four_way_nli_summary.json`, with per-record decisions in
`outputs/max_and_four_way_nli_decisions.jsonl`. Neither method uses a learned
threshold or human calibration.

## 4. Optional human validation

The default is 200 rationale-pipeline pairs, balanced by pipeline and predicted
label as far as the available data allows:

```bash
python3 dt_code/experimentation_code/rationale_nli_audit/prepare_human_sample.py \
  --sample-size 200
```

Open `outputs/human_rationale_sample.csv`. Annotators see only an anonymized
item ID and rationale. They must fill:

- `expresses_wrong_arity`
- `expresses_antecedent_mismatch`
- `expresses_wrong_rule`
- `expresses_correct`
- `no_clear_diagnosis`
- optional `notes`

Use `1` for selected and `0` for not selected. Multiple expressed labels are
allowed. Set `no_clear_diagnosis=1` only when no class is explicit.

Each annotator should work from a separate copy. Do not share annotations until
both files are complete.

### Compare annotators and adjudicate

```bash
python3 dt_code/experimentation_code/rationale_nli_audit/compare_human_annotations.py \
  --annotator-a path/to/annotator_a.csv \
  --annotator-b path/to/annotator_b.csv
```

This reports exact annotation-set agreement and per-category Cohen's kappa. It
also writes a disagreement CSV. Resolve those cases in a separate adjudicated
copy; preserve both original annotation files.

### Calibrate and evaluate

After adjudicating the two human files into one CSV with the same columns:

```bash
python3 dt_code/experimentation_code/rationale_nli_audit/calibrate_and_report.py \
  --annotations outputs/human_rationale_sample_adjudicated.csv
```

The script uses a deterministic 50/50 calibration/test split:

- calibration split: select entailment and ambiguity-margin thresholds;
- held-out test split: report exact-set accuracy, per-label precision/recall/F1,
  macro-F1, and coverage.

It writes:

```text
outputs/calibration_report.json
outputs/all_pipeline_decisions.jsonl
outputs/all_pipeline_summary.json
```

The calibrated thresholds are then applied to all scored rationales.

## Interpretation

Keep these measurements separate:

- `predicted_label_alignment`: whether the expressed diagnosis equals the
  baseline prediction;
- `gold_label_alignment`: whether the expressed diagnosis equals verifier gold;
- `mixed`: more than one class is strongly expressed;
- `ambiguous`: evidence is insufficiently separated;
- `no_diagnosis`: no class crosses the calibrated entailment threshold.

BART is a supplementary, automated language-consistency evaluator. The
symbolic verifier remains the source of logical ground truth. The direct report
does not claim that BART itself verifies the proof.
