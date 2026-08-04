# Correct Diagnosis, Better Feedback

An anonymized research artifact for a symbolic-verifier framework that
generates diagnostically grounded feedback for propositional-logic proofs.

The repository contains the code and datasets required to inspect and rerun
the paper pipeline:

1. construct and validate proof-action examples;
2. compare a zero-shot detector, an SFT detector, and a symbolic verifier;
3. generate diagnosis-conditioned rationales;
4. classify rationale meaning with BART-large-MNLI;
5. generate student-facing feedback;
6. evaluate feedback with separate quality and diagnostic judges; and
7. conduct blinded human annotation studies.

## Repository layout

```text
dt_code/
  error_trace_component/       proof-action trace construction
  utils/rule_validator.py      symbolic rule and structure validation
  experimentation_code/
    datasets/                  experiment set and SFT splits
    experiment_dataset_v2/     deterministic 600-item dataset revision
    experiment_v2_runner/      detector, rationale, and feedback pipeline
    rationale_nli_audit/       BART-MNLI scoring and reports
    rationale_human_validation/ rationale annotation application
    feedback_judge_human_validation/ feedback-judge annotation application
    diagnostic-accuracy-judge.py diagnostic judge
  feedback_frontend/           proof-action IRR annotation application
notebooks/
  sft_training_and_verifier.ipynb  output-free SFT training notebook
```

## Data

The canonical experiment data are in
`dt_code/experimentation_code/datasets/`. The version used by the final
experiment is
`dt_code/experimentation_code/experiment_dataset_v2/experiment_set_v2.jsonl`.
It contains 600 unique instances, balanced across the four diagnostic labels.

The validator trace files used to rebuild the revised set are under
`dt_code/error_trace_component/outputs/`. They contain proof-board states and
actions, not generated LLM responses.

## Installation

Create a standard Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Apple-Silicon generation, install `mlx-lm` separately. SFT training uses
the additional packages shown in the output-free training notebook.

Copy `.env.example` to `.env` only when running the OpenAI judges:

```bash
cp .env.example .env
```

## Core commands

Validate or rebuild the final dataset:

```bash
python3 dt_code/experimentation_code/experiment_dataset_v2/build_experiment_v2.py
```

Score rationale files with BART-large-MNLI:

```bash
python3 dt_code/experimentation_code/rationale_nli_audit/score_rationales.py --help
```

Inspect the versioned experiment runner:

```bash
python3 dt_code/experimentation_code/experiment_v2_runner/run_v2.py --help
```

Each annotation application has its own README with local start and analysis
instructions.

## Deliberately excluded artifacts

To preserve anonymity and keep the artifact clean, this repository does not
contain API keys, virtual environments, model weights or adapters, raw model
generations, LLM-judge result files, annotation exports, annotator identities,
or browser progress. Scripts write regenerated artifacts to ignored output
directories.

## Reproducibility note

Model-dependent stages require access to the model identifiers declared in
the scripts. OpenAI-judge runs require an `OPENAI_API_KEY`. Random seeds,
prompt templates, dataset construction rules, and evaluation rubrics are
versioned in the repository.
