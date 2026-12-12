"""Matrix-free Schur products, least entries and personalised PageRank.

Eigenvalues use the column order of the dense reference bases. The FFT
construction needs two multipliers acting on positive frequencies and
their complex conjugates.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]
Basis = Literal["walsh", "canonical", "phase"]
Transform = Callable[[Vector], Vector]


def _vector(x: ArrayLike, n: int | None = None) -> Vector:
    """Check that the input is a finite real vector of the required size."""
    if np.iscomplexobj(x):
        raise ValueError("A real vector is required.")
    y = np.asarray(x, dtype=np.float64)
    if y.ndim != 1 or not y.size or (n is not None and y.size != n):
        raise ValueError("Invalid vector length or shape.")
    if not np.isfinite(y).all():
        raise ValueError("The vector contains a non-finite entry.")
    return y


def fwht(x: ArrayLike) -> Vector:
    """Apply the unnormalised fast Walsh–Hadamard transform.

    Parameters
    ----------
    x : array_like
        Real vector of length a power of two, in Sylvester order.

    Returns
    -------
    numpy.ndarray
        A new array containing the transform. Applying it twice gives n*x.
    """
    y = _vector(x).copy()
    if y.size & (y.size - 1):
        raise ValueError("The Walsh transform requires a power of two.")
    h = 1
    while h < y.size:
        blocks = y.reshape(-1, 2, h)
        first = blocks[:, 0].copy()
        blocks[:, 0] += blocks[:, 1]
        np.subtract(first, blocks[:, 1], out=blocks[:, 1])
        h *= 2
    return y


class SchurOperator:
    """Represent a real symmetric Schur realisation with the prescribed spectrum.

    Parameters
    ----------
    lambdas : array_like
        Eigenvalues in dense basis order, starting with 1. The canonical
        order pairs columns j and n-j. The phase basis interleaves sine and
        cosine columns and ends with the alternating column for even n.
    basis : {'walsh', 'canonical', 'phase'}
        Sylvester, canonical Hartley or phase-optimised cycle basis.
    transform : callable, optional
        Alternative unnormalised Walsh transform with the same contract
        as fwht. Only used for the Walsh basis.

    Notes
    -----
    A signed matrix is allowed so that failed realisations can be detected.
    The pagerank method requires a stochastic matrix. Each product costs
    O(n log n) operations and uses O(n) space.
    """

    def __init__(
        self, lambdas: ArrayLike, basis: Basis, *, transform: Transform = fwht
    ) -> None:
        lam = _vector(lambdas).copy()
        n = lam.size
        if n < 2 or lam[0] != 1:
            raise ValueError("Require order at least 2 and leading eigenvalue 1.")
        if basis not in ("walsh", "canonical", "phase"):
            raise ValueError("Unknown basis.")
        if basis == "walsh" and n & (n - 1):
            raise ValueError("The Walsh basis requires a power of two.")
        lam.flags.writeable = False
        self.lambdas = lam
        self.n = n
        self.basis = basis
        self._transform = transform
        if basis != "walsh":
            m = (n - 1) // 2
            size = 1 + n // 2
            self._a = np.empty(size, dtype=float)
            self._b = np.zeros(size, dtype=complex)
            self._a[0] = 1.0
            if basis == "canonical":
                sine, cosine = lam[1 : m + 1], lam[: n - m - 1 : -1]
                phase_factor = 1j
            else:
                sine, cosine = lam[1 : 2 * m + 1 : 2], lam[2 : 2 * m + 1 : 2]
                # order = n / gcd(n,4*j), so 2*phi = pi/(2*order)
                order = n // np.gcd(n, 4 * np.arange(1, m + 1))
                phase_factor = np.exp((0.5j * np.pi) / order)
            self._a[1 : m + 1] = (sine + cosine) * 0.5
            self._b[1 : m + 1] = (cosine - sine) * 0.5 * phase_factor
            if n % 2 == 0:
                self._a[-1] = lam[n // 2] if basis == "canonical" else lam[-1]

    def matvec(self, x: ArrayLike) -> Vector:
        """Multiply the implicit matrix by a vector.

        Parameters
        ----------
        x : array_like
            A real vector with n entries.

        Returns
        -------
        numpy.ndarray
            The matrix–vector product.
        """
        y = _vector(x, self.n)
        if self.basis == "walsh":
            return self._transform(self.lambdas * self._transform(y)) / self.n
        z = np.fft.rfft(y)
        return np.fft.irfft(self._a * z + self._b * z.conj(), n=self.n)

    def kernels(self) -> tuple[Vector, ...]:
        """Compute the kernel vectors representing every entry.

        Returns
        -------
        tuple of numpy.ndarray
            One vector f for Walsh, where P[i,j] = f[i XOR j], or two
            vectors a,b for cycles, where P[i,j] = a[i-j] + b[i+j]
            with indices taken modulo n.
        """
        if self.basis == "walsh":
            return (self._transform(self.lambdas) / self.n,)
        return np.fft.irfft(self._a, n=self.n), np.fft.irfft(self._b, n=self.n)

    def kernel_minimum(self) -> float:
        """Form all kernel vectors and find the global minimum.

        Returns
        -------
        float
            Least entry over all pairs of indices for arbitrary spectra.
        """
        if self.basis == "walsh":
            return float(self.kernels()[0].min())
        a, b = self.kernels()
        if self.n % 2:
            return float(a.min() + b.min())
        return float(min(a[i::2].min() + b[i::2].min() for i in (0, 1)))

    @cached_property
    def _minimum(self) -> float:
        """Cache the minimum for subsequent PageRank solves."""
        if np.max(self.lambdas[1:]) > 0:
            return self.kernel_minimum()
        # For non-positive secondary eigenvalues the minimum is on the
        # diagonal. Its mean is the trace divided by n.
        mean = float(self.lambdas.sum() / self.n)
        if self.basis == "walsh":
            return mean
        h = np.fft.irfft(self._b, n=self.n)
        return mean + float(h[:: (1 if self.n % 2 else 2)].min())

    def min_entry(self) -> float:
        """Find the least entry, restricting to the diagonal when possible.

        Returns
        -------
        float
            Minimum over all entries, up to floating-point round-off.
        """
        return self._minimum

    def pagerank(self, v: ArrayLike, c: float = 0.85) -> Vector:
        """Solve the personalised PageRank equation by spectral filtering.

        Parameters
        ----------
        v : array_like
            A probability vector with n entries.
        c : float, optional
            Damping parameter in [0,1]. For c=1 return the consensus
            limit, provided all secondary eigenvalues have modulus below 1.

        Returns
        -------
        numpy.ndarray
            Stationary probability vector for the column convention.

        Raises
        ------
        ValueError
            For invalid inputs, a signed matrix or a non-contracting c=1 case.
        """
        v = _vector(v, self.n)
        if not 0 <= c <= 1 or v.min() < 0 or abs(v.sum() - 1) > 1e-12:
            raise ValueError("Expected a probability vector and 0 <= c <= 1.")
        if self.min_entry() * self.n < -1e-12:
            raise ValueError("PageRank requires an entrywise non-negative matrix.")
        if c == 1.0:
            if np.max(np.abs(self.lambdas[1:])) >= 1:
                raise ValueError(
                    "Consensus requires a strict contraction off the constants."
                )
            return np.full(self.n, 1.0 / self.n)
        mu = np.empty(self.n)
        mu[0] = 1
        mu[1:] = (1 - c) / (1 - c * self.lambdas[1:])
        return SchurOperator(mu, self.basis, transform=self._transform).matvec(v)
