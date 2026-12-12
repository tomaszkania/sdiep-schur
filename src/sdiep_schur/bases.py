"""Structured orthogonal bases for Schur-template SDIEP constructions."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .theory import is_prime


@dataclass
class OrthogonalBasis:
    """Orthogonal matrix with Perron column ``1/sqrt(n)``.

    Parameters
    ----------
    n:
        Dimension.
    Q:
        Real orthogonal matrix.
    """

    n: int
    Q: np.ndarray

    def __post_init__(self) -> None:
        if self.Q.shape != (self.n, self.n):
            raise ValueError("Q must have shape (n, n).")
        if not np.allclose(self.Q.T @ self.Q, np.eye(self.n), atol=1e-10, rtol=0.0):
            raise ValueError("Q must be orthogonal.")
        perron = np.ones(self.n) / math.sqrt(self.n)
        if not np.allclose(self.Q[:, 0], perron, atol=1e-10, rtol=0.0):
            raise ValueError("The first column of Q must be the Perron vector.")

    def compute_P(self, lambdas: np.ndarray) -> np.ndarray:
        """Return the dense Schur realisation.

        Parameters
        ----------
        lambdas : numpy.ndarray
            Ordered spectrum with one eigenvalue per column of the basis.

        Returns
        -------
        numpy.ndarray
            The matrix obtained by column scaling and one dense product.
        """
        if lambdas.shape != (self.n,):
            raise ValueError("lambdas must have shape (n,).")
        return (self.Q * lambdas) @ self.Q.T

    def coherence(self) -> float:
        """Return ``M(Q) = n max_{j>=1} ||q_j||_inf^2``."""
        col_norms = np.max(np.abs(self.Q[:, 1:]), axis=0)
        return float(self.n * np.max(col_norms**2))

    def min_entry(self, lambdas: np.ndarray) -> float:
        """Return the minimum entry of ``P(Λ)``."""
        return float(self.compute_P(lambdas).min())


@dataclass
class CycleBasis(OrthogonalBasis):
    """Canonical real cycle basis used in the paper."""

    @staticmethod
    def _build_Q(n: int) -> np.ndarray:
        q = np.zeros((n, n), dtype=float)
        q[:, 0] = 1.0 / math.sqrt(n)
        grid = np.arange(n)
        for k in range(1, n):
            q[:, k] = math.sqrt(2.0 / n) * np.sin(2.0 * math.pi * k * grid / n + math.pi / 4.0)
        return q

    @classmethod
    def create(cls, n: int) -> CycleBasis:
        """Construct and validate the basis of order ``n``."""
        return cls(n=n, Q=cls._build_Q(n))


@dataclass
class PhaseOptimisedCycleBasis(OrthogonalBasis):
    """Cycle basis with phase chosen to minimise the peak sup norm."""

    @staticmethod
    def _phi_optimal(n: int, j: int) -> float:
        n_prime = n // math.gcd(n, j)
        order = n_prime // math.gcd(n_prime, 4)
        spacing = (math.pi / 2.0) / order
        return spacing / 2.0

    @staticmethod
    def _build_Q(n: int) -> np.ndarray:
        cols = [np.ones(n) / math.sqrt(n)]
        grid = np.arange(n)
        for j in range(1, (n - 1) // 2 + 1):
            phi = PhaseOptimisedCycleBasis._phi_optimal(n, j)
            cols.append(math.sqrt(2.0 / n) * np.sin(2.0 * math.pi * j * grid / n + phi))
            cols.append(math.sqrt(2.0 / n) * np.cos(2.0 * math.pi * j * grid / n + phi))
        if n % 2 == 0:
            cols.append((-1.0) ** grid / math.sqrt(n))
        # The pairs are orthogonal by Fourier orthogonality. Reorthogonalising
        # would introduce a cubic step into a quadratic construction.
        return np.column_stack(cols)

    @classmethod
    def create(cls, n: int) -> PhaseOptimisedCycleBasis:
        """Construct and validate the basis of order ``n``."""
        return cls(n=n, Q=cls._build_Q(n))


@dataclass
class WalshHadamardBasis(OrthogonalBasis):
    """Walsh--Hadamard basis for powers of two."""

    @staticmethod
    def _hadamard_sylvester(n: int) -> np.ndarray:
        if n < 1 or (n & (n - 1)) != 0:
            raise ValueError("n must be a power of two.")
        h = np.array([[1.0]])
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        return h

    @classmethod
    def _build_Q(cls, n: int) -> np.ndarray:
        """Return the normalised Sylvester matrix in natural order."""
        return cls._hadamard_sylvester(n) / math.sqrt(n)

    @classmethod
    def create(cls, n: int) -> WalshHadamardBasis:
        """Construct and validate the basis of order ``n``."""
        return cls(n=n, Q=cls._build_Q(n))


@dataclass
class PaleyHadamardBasis(OrthogonalBasis):
    """Paley type-I Hadamard basis for ``q ≡ 3 (mod 4)`` prime."""

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        a %= p
        if a == 0:
            return 0
        ls = pow(a, (p - 1) // 2, p)
        return 1 if ls == 1 else -1

    @staticmethod
    def _build_hadamard_paley(q: int) -> np.ndarray:
        if q < 3 or q % 4 != 3 or not is_prime(q):
            raise ValueError("q must be prime and congruent to 3 modulo 4.")
        a = np.empty((q, q), dtype=float)
        for x in range(q):
            for y in range(q):
                if x == y:
                    a[x, y] = 1.0
                else:
                    a[x, y] = (
                        1.0 if PaleyHadamardBasis._legendre_symbol((x - y) % q, q) == 1 else -1.0
                    )
        h = np.empty((q + 1, q + 1), dtype=float)
        h[0, 0] = 1.0
        h[0, 1:] = 1.0
        h[1:, 0] = -1.0
        h[1:, 1:] = a
        h[1:] *= -1.0
        return h / math.sqrt(q + 1)

    @classmethod
    def create(cls, q: int) -> PaleyHadamardBasis:
        """Construct the normalised basis of order ``q + 1`` for a prime ``q``."""
        qmat = cls._build_hadamard_paley(q)
        return cls(n=q + 1, Q=qmat)
