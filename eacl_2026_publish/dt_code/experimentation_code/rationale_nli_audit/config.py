"""Versioned configuration for the isolated rationale NLI audit."""

from pathlib import Path


AUDIT_VERSION = "rationale-nli-audit-v3-original-templates"
MODEL_NAME = "facebook/bart-large-mnli"

AUDIT_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = AUDIT_DIR.parent
OUTPUT_DIR = AUDIT_DIR / "outputs"

LABELS = (
    "wrong_arity",
    "antecedent_mismatch",
    "wrong_rule",
    "correct",
)

EXPECTED_EXPERIMENT_SIZE = 600
EXPECTED_GOLD_PER_LABEL = 150

# The first three lists are copied verbatim from the original experimentation
# notebook.  The correct templates are deliberately narrow: each asserts only
# that the attempted step is valid, without adding praise or a next-step claim.
HYPOTHESES = {
    "wrong_arity": (
        "The student selected the wrong number of formulas for the clicked rule.",
        "The rule needs a different number of prior lines than were selected.",
        "Too few or too many formulas were selected for this rule.",
        "The number of selected formulas does not match what the rule requires.",
        "The student selected an incorrect count of formulas.",
    ),
    "wrong_rule": (
        "The student chose an inference rule that does not apply to the selected formulas.",
        "The clicked rule cannot produce a valid derivation from these formulas.",
        "A different rule should have been chosen for these selected formulas.",
        "The student applied the wrong inference rule to otherwise valid formula selections.",
        "The rule clicked does not match the logical form of the selected formulas.",
    ),
    "antecedent_mismatch": (
        "The student's selected formulas do not satisfy the structural pattern of the clicked rule.",
        "The selected formulas do not satisfy the structural pattern of the clicked rule.",
        "The formulas do not match the antecedent requirements of the clicked rule.",
        "The arity is correct but the formulas do not structurally match the clicked rule.",
        "The clicked rule cannot be applied because the formula types don't match its pattern.",
    ),
    "correct": (
        "The student's attempted proof step is correct.",
        "The selected formulas validly support applying the clicked rule.",
        "The clicked rule is correctly applied to the selected formulas.",
        "The student's selected formulas satisfy the requirements of the clicked rule.",
        "The attempted inference is valid and contains no structural error.",
    ),
}

PIPELINES = (
    {
        "name": "prompt_only",
        "path": (
            EXPERIMENT_DIR
            / "pipeline-responses-with-feedback"
            / "b0_with_feedback.json"
        ),
        "prediction_field": "b0_detected_error",
    },
    {
        "name": "finetuned",
        "path": (
            EXPERIMENT_DIR
            / "pipeline-responses-with-feedback"
            / "b1_with_feedback.json"
        ),
        "prediction_field": "b1_detected_error",
    },
    {
        "name": "symbolic",
        "path": (
            EXPERIMENT_DIR
            / "pipeline-responses-with-feedback"
            / "main_with_feedback.json"
        ),
        "prediction_field": "label",
    },
)


def normalize_label(value):
    mapping = {
        "incorrect_rule": "wrong_rule",
        "valid": "correct",
        "CORRECT": "correct",
    }
    normalized = mapping.get(value, value)
    return normalized if normalized in LABELS else None
