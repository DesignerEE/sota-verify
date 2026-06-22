"""SOTA Verification Suite — 6-test methodology for scoring formula validation."""

from .core import (
    run_all,
    run_all_original,
    test_combined_score,
    test_robustness,
    test_gradients,
    test_baseline_comparison,
    test_axioms,
    test_cross_instance,
)

__version__ = "0.1.0-corrected"
__all__ = [
    "run_all",
    "run_all_original",
    "test_combined_score",
    "test_robustness",
    "test_gradients",
    "test_baseline_comparison",
    "test_axioms",
    "test_cross_instance",
]
