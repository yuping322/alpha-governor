"""Fixed-methodology, variable-factor & variable-pool batch mining engine (v9.2)."""

from .candidate_bank import (
    CANDIDATE_SPECS,
    CandidateSpec,
    MarketDataBundle,
    compute_candidate_factors,
    compute_v91_core_factors,
)
from .factory import (
    FactorMiningFactory,
    FactorPoolScore,
    MiningConfig,
    MiningReport,
)
from .pool_matrix import (
    PoolDefinition,
    PoolMatrixBuilder,
    PoolMatrixConfig,
)

__all__ = [
    "CANDIDATE_SPECS",
    "CandidateSpec",
    "FactorMiningFactory",
    "FactorPoolScore",
    "MarketDataBundle",
    "MiningConfig",
    "MiningReport",
    "PoolDefinition",
    "PoolMatrixBuilder",
    "PoolMatrixConfig",
    "compute_candidate_factors",
    "compute_v91_core_factors",
]
