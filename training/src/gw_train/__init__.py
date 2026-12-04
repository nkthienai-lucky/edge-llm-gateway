"""Training, teacher synthesis, anti-leakage, and evaluation utilities for edge-llm-gateway."""

from gw_train.common import (
    compute_field_f1,
    evaluate_predictions,
    filter_training_leakage,
    load_jsonl,
    normalize_prompt_text,
    sha256_file,
    validate_json_against_schema,
    write_jsonl,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "compute_field_f1",
    "evaluate_predictions",
    "filter_training_leakage",
    "load_jsonl",
    "normalize_prompt_text",
    "sha256_file",
    "validate_json_against_schema",
    "write_jsonl",
]
