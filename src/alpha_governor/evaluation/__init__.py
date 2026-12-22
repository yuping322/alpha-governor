"""Live governance diagnostics: redundancy clustering, crowding, rolling metrics, and lifecycle.

Offline factor admission and 6-Gate evaluation are delegated exclusively to ``factor-evaluation``
(see ``alpha_governor.mining.fe_pipeline``).
"""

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
    "evaluate_factor_window",
    "find_redundant_pairs",
    "gram_schmidt_orthogonalize",
]
