# Dataset description

## Final experiment set

`experiment_set_v2.jsonl` contains 600 proof-action instances:

- 150 `wrong_arity`;
- 150 `antecedent_mismatch`;
- 150 `wrong_rule`; and
- 150 `correct`.

Each record contains an anonymized UID, a problem identifier, the clicked
rule, selected formulas, a cleaned proof board, and the verifier diagnosis.

## SFT splits

The `datasets/` directory also contains the frozen SFT train, validation, and
test splits. Dataset construction excludes overlap between these splits and
replacement examples used in the final experiment set.

## Provenance

The deterministic builder and replacement manifest are in
`experiment_dataset_v2/`. The builder draws replacement candidates from the
validator traces under `error_trace_component/outputs/` using a fixed seed.

No LLM-generated rationale, feedback, judgment, or human annotation is part
of the released dataset.
