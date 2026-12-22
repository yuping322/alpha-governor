"""Unified Alpha-Governor v11.0 governance, weighting, crowding, lifecycle, and regime tilting."""

from .crowding import (
    CrowdingConfig,
    compute_causal_crowding_percentile,
    compute_cross_sectional_crowding_raw,
)
from .governor import (
    UnifiedAlphaGovernor,
    UnifiedGovernorConfig,
    WeightMode,
    bounded_rank_percentile,
)
from .lifecycle import (
    FactorState,
    LifecycleConfig,
    LifecycleManager,
)
from .regime_tilt import (
    BoundedRegimeTilter,
    CausalAShareRegimeClassifier,
    FactorMetaProtocol,
    RegimeClassifierConfig,
)
from .weights import (
    EndogenousWeightConfig,
    compute_endogenous_weights,
    ClusterWeightResult,
    _enforce_simplex_caps,
    apply_crowding_discount,
    build_static9_invvol_ir_weights,
    cluster_capped_weights,
    compute_correlation_penalty,
    compute_shrunk_ir,
    project_capped_weights,
    resolve_family_map,
    shrunk_ir_weights,
)

__all__ = [
    "BoundedRegimeTilter",
    "CausalAShareRegimeClassifier",
    "EndogenousWeightConfig",
    "RegimeClassifierConfig",
    "compute_endogenous_weights",
    "ClusterWeightResult",
    "CrowdingConfig",
    "FactorMetaProtocol",
    "FactorState",
    "LifecycleConfig",
    "LifecycleManager",
    "UnifiedAlphaGovernor",
    "UnifiedGovernorConfig",
    "WeightMode",
    "_enforce_simplex_caps",
    "apply_crowding_discount",
    "bounded_rank_percentile",
    "build_static9_invvol_ir_weights",
    "cluster_capped_weights",
    "compute_causal_crowding_percentile",
    "compute_cross_sectional_crowding_raw",
    "compute_correlation_penalty",
    "compute_shrunk_ir",
    "project_capped_weights",
    "resolve_family_map",
    "shrunk_ir_weights",
]
