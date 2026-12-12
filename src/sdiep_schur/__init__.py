"""Public API of the matrix-free and dense Schur realisations."""

from .assignment import AdaptiveSchurOperator
from .bases import (
    CycleBasis,
    OrthogonalBasis,
    PaleyHadamardBasis,
    PhaseOptimisedCycleBasis,
    WalshHadamardBasis,
)
from .experiments import (
    computational_cost,
    convergence_study,
    sharpness_curve,
    success_rate_grid,
    systematic_coherence,
    threshold_landscape,
)
from .matrix_free import SchurOperator, fwht
from .sampling import dirichlet_suleimanova, wilson_interval
from .theory import (
    delta_cycle,
    delta_phase,
    hadamard_orders_up_to,
    is_prime,
    rho_mod8,
    trace_threshold,
)

__all__ = [
    "AdaptiveSchurOperator",
    "SchurOperator",
    "fwht",
    "CycleBasis",
    "OrthogonalBasis",
    "PaleyHadamardBasis",
    "PhaseOptimisedCycleBasis",
    "WalshHadamardBasis",
    "computational_cost",
    "convergence_study",
    "sharpness_curve",
    "success_rate_grid",
    "systematic_coherence",
    "threshold_landscape",
    "dirichlet_suleimanova",
    "wilson_interval",
    "delta_cycle",
    "delta_phase",
    "hadamard_orders_up_to",
    "is_prime",
    "rho_mod8",
    "trace_threshold",
]
