# Version-2 experiment runner

This directory is isolated from v1. It never imports v1 generations.

Run the safe preflight first:

```bash
source .venv-mlx/bin/activate
python3 dt_code/experimentation_code/experiment_v2_runner/run_v2.py \
  --stage preflight
```

Preflight rebuilds and validates the 600-record dataset, writes a run manifest,
and converts the stored PEFT adapter into the tensor layout expected by
`mlx-lm`. It does not generate model responses.

Then validate the converted adapter against 16 saved fine-tuned predictions:

```bash
python3 dt_code/experimentation_code/experiment_v2_runner/run_v2.py \
  --stage validate-adapter
```

The preferred CUDA-free validation uses the unchanged PEFT adapter on Apple
MPS:

```bash
source .venv-peft-mps/bin/activate
python3 dt_code/experimentation_code/experiment_v2_runner/run_v2.py \
  --stage validate-peft-mps
```

The three versioned generation prompts are stored under `prompts/`. Full
generation remains locked until the generation engine has passed a
prompt-only, fine-tuned, and symbolic smoke test.
