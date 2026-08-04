# Feedback generation

`generate_pipeline_feedback.py` fills the missing student-facing feedback for
the three 600-instance experiment pipelines without rerunning classification or
hint-rationale generation.

## Inputs

- `datasets/experiment_set.jsonl`: proof context keyed by UID
- `pipeline-responses/b0_no_message_bart.json`: prompt-only results
- `pipeline-responses/b1_no_message_bart.json`: fine-tuned results
- `pipeline-responses/main_no_message_bart.json`: symbolic-verifier results

The generator uses each pipeline's own detected label:

- prompt-only: `b0_detected_error`
- fine-tuned: `b1_detected_error`
- symbolic verifier: `label`

## Colab/GPU run

First validate all inputs without loading the model:

```bash
python dt_code/experimentation_code/generate_pipeline_feedback.py \
  --validate-only
```

Then generate missing feedback:

```bash
python dt_code/experimentation_code/generate_pipeline_feedback.py
```

The backend is selected automatically:

```text
macOS Apple silicon: MLX
Linux with CUDA: Unsloth
```

Default models:

```text
MLX: mlx-community/Meta-Llama-3.1-8B-Instruct-4bit
Unsloth: unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit
```

To benchmark ten generations per pipeline:

```bash
python dt_code/experimentation_code/generate_pipeline_feedback.py \
  --max-records 10
```

Run the same command again to resume. Each completed response is immediately
written to a hidden progress JSONL file in
`pipeline-responses-with-feedback/`.

By default, existing feedback is preserved. This means the expected workload
is:

- prompt-only: 600 generations
- fine-tuned: 600 generations
- symbolic verifier: 150 generations
- total: 1,350 generations

Use `--regenerate-all` only when all three pipelines should receive freshly
generated feedback from the same run (1,800 generations).

## Outputs

- `pipeline-responses-with-feedback/b0_with_feedback.json`
- `pipeline-responses-with-feedback/b1_with_feedback.json`
- `pipeline-responses-with-feedback/main_with_feedback.json`

Every output preserves the original result fields and adds:

```json
{
  "feedback_text": "Student-facing Socratic feedback.",
  "shown_rule_hint": "DS"
}
```

Once generation is complete, each output reports 600 of 600 non-empty feedback
records and can be passed directly to `llm-as-a-judge.py`.
