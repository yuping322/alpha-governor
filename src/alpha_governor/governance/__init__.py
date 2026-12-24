"""Unified Alpha-Governor v11.0 governance, weighting, crowding, lifecycle, and regime tilting."""

from .conditional_regime import (
    ConditionalGateCheck,
    ConditionalRegimeConfig,
    ConditionalRegimeResult,
    evaluate_conditional_regime,
)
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
    ClusterWeightResult,
    EndogenousWeightConfig,
    _enforce_simplex_caps,
    apply_crowding_discount,
    build_static9_invvol_ir_weights,
    cluster_capped_weights,
    compute_correlation_penalty,
    compute_endogenous_weights,
    compute_shrunk_ir,
    project_capped_weights,
    resolve_family_map,
    shrunk_ir_weights,
)

__all__ = [
    "BoundedRegimeTilter",
    "CausalAShareRegimeClassifier",
    "ClusterWeightResult",
    "ConditionalGateCheck",
    "ConditionalRegimeConfig",
    "ConditionalRegimeResult",
    "CrowdingConfig",
    "EndogenousWeightConfig",
    "FactorMetaProtocol",
    "FactorState",
    "LifecycleConfig",
    "LifecycleManager",
    "RegimeClassifierConfig",
    "UnifiedAlphaGovernor",
    "UnifiedGovernorConfig",
    "WeightMode",
    "_enforce_simplex_caps",
    "apply_crowding_discount",
    "bounded_rank_percentile",
    "build_static9_invvol_ir_weights",
    "cluster_capped_weights",
    "compute_causal_crowding_percentile",
    "compute_correlation_penalty",
    "compute_cross_sectional_crowding_raw",
    "compute_endogenous_weights",
    "compute_shrunk_ir",
    "evaluate_conditional_regime",
    "project_capped_weights",
    "resolve_family_map",
    "shrunk_ir_weights",
]
