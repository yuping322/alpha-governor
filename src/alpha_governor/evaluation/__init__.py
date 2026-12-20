"""Multi-horizon factor evaluation, redundancy clustering, admission, and lifecycle management."""

from .admission import (
    AdmissionConfig,
    AdmissionResult,
    estimate_signal_half_life,
    evaluate_factor_admission,
    run_admission_batch,
)
from .clustering import (
    compute_correlation_penalty,
    compute_cross_sectional_corr,
    compute_top_overlap,
    find_redundant_pairs,
    gram_schmidt_orthogonalize,
)
from .lifecycle import (
    FactorState,
    LifecycleConfig,
    LifecycleManager,
)
from .metrics import (
    compute_daily_rank_ic,
    compute_marginal_ic,
    evaluate_factor_window,
)

__all__ = [
    "AdmissionConfig",
    "AdmissionResult",
    "FactorState",
    "LifecycleConfig",
    "LifecycleManager",
    "compute_correlation_penalty",
    "compute_cross_sectional_corr",
    "compute_daily_rank_ic",
    "compute_marginal_ic",
    "compute_top_overlap",
    "estimate_signal_half_life",
    "evaluate_factor_admission",
    "evaluate_factor_window",
    "find_redundant_pairs",
    "gram_schmidt_orthogonalize",
    "run_admission_batch",
]
