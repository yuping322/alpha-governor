"""Candidate factor generation, stock-pool masking, and factor-evaluation 6-Gate pipeline."""

from .candidate_bank import (
    CANDIDATE_SPECS,
    CandidateSpec,
    MarketDataBundle,
    compute_candidate_factors,
    compute_v91_core_factors,
)
from .fe_pipeline import (
    FEBatchAuditConfig,
    MultiPoolAuditReport,
    evaluate_candidates_with_factor_evaluation,
)
from .pool_matrix import (
    PoolDefinition,
    PoolMatrixBuilder,
    PoolMatrixConfig,
)

__all__ = [
    "CANDIDATE_SPECS",
    "CandidateSpec",
    "FEBatchAuditConfig",
    "MarketDataBundle",
    "MultiPoolAuditReport",
    "PoolDefinition",
    "PoolMatrixBuilder",
    "PoolMatrixConfig",
    "compute_candidate_factors",
    "compute_v91_core_factors",
    "evaluate_candidates_with_factor_evaluation",
]
