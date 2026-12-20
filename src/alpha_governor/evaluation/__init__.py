"""Multi-horizon factor evaluation, redundancy clustering, crowding, admission, and lifecycle."""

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
from .crowding import (
    CrowdingConfig,
    apply_crowding_discount,
    compute_causal_crowding_percentile,
    compute_cross_sectional_crowding_raw,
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
    "CrowdingConfig",
    "FactorState",
    "LifecycleConfig",
    "LifecycleManager",
    "apply_crowding_discount",
    "compute_causal_crowding_percentile",
    "compute_correlation_penalty",
    "compute_cross_sectional_corr",
    "compute_cross_sectional_crowding_raw",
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
