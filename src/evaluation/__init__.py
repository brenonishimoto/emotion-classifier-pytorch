"""Comparative evaluation and metrics reporting."""

from src.evaluation.evaluate import (
    build_comparison_summary,
    compute_classification_metrics,
    evaluate_scratch,
    evaluate_transformer,
    load_scratch_artifacts,
    load_transformer_artifacts,
    measure_inference_latency,
    run_evaluation,
)

__all__ = [
    "build_comparison_summary",
    "compute_classification_metrics",
    "evaluate_scratch",
    "evaluate_transformer",
    "load_scratch_artifacts",
    "load_transformer_artifacts",
    "measure_inference_latency",
    "run_evaluation",
]
