"""Alpha-Governor v11.0: Dynamic stock clustering, factor governance, and dual-cap execution."""

from .audit import PortfolioBetaAudit, audit_portfolio_beta_exposure
from .clustering import (
    META_HIGH_VOL,
    META_LOW_VOL,
    UNCLUSTERED_LABEL,
    DeterministicStockClusterer,
    StockClusterConfig,
    StockClusterSnapshot,
    WardClusterResidualizer,
    WardResidualizerConfig,
    apply_neutralization,
)
from .contracts import (
    SCHEMA_VERSION_MANIFEST_V1,
    BinaryGateRule,
    ContinuousAvoidGateRule,
    FactorMeta,
    RegimeState,
    load_factor_metas_from_manifest,
)
from .execution import (
    DualCapBasketConfig,
    DualHorizonStaggeredExecutor,
    ExecutionOverlay1d,
    SleeveExecutionConfig,
    build_dual_cap_buffered_basket,
    build_static_hybrid_executor,
    half_life_sell_buffer_pct,
)
from .governance import (
    BoundedRegimeTilter,
    CrowdingConfig,
    FactorState,
    LifecycleConfig,
    LifecycleManager,
    UnifiedAlphaGovernor,
    UnifiedGovernorConfig,
    bounded_rank_percentile,
)

__version__ = "11.0.0"

__all__ = [
    "META_HIGH_VOL",
    "META_LOW_VOL",
    "SCHEMA_VERSION_MANIFEST_V1",
    "UNCLUSTERED_LABEL",
    "BinaryGateRule",
    "BoundedRegimeTilter",
    "ContinuousAvoidGateRule",
    "CrowdingConfig",
    "DeterministicStockClusterer",
    "DualCapBasketConfig",
    "DualHorizonStaggeredExecutor",
    "ExecutionOverlay1d",
    "FactorMeta",
    "FactorState",
    "LifecycleConfig",
    "LifecycleManager",
    "PortfolioBetaAudit",
    "RegimeState",
    "SleeveExecutionConfig",
    "StockClusterConfig",
    "StockClusterSnapshot",
    "UnifiedAlphaGovernor",
    "UnifiedGovernorConfig",
    "WardClusterResidualizer",
    "WardResidualizerConfig",
    "__version__",
    "apply_neutralization",
    "audit_portfolio_beta_exposure",
    "bounded_rank_percentile",
    "build_dual_cap_buffered_basket",
    "build_static_hybrid_executor",
    "half_life_sell_buffer_pct",
    "load_factor_metas_from_manifest",
]
