"""Matrix-free realisation by alternating eigenvalues and Schur–Horn rotations.

The input begins with the Perron eigenvalue.  The remaining eigenvalues may
be given in any order.  Sorting costs O(n log n), storing the operator costs
O(n), and each orthogonal transform costs O(n log n).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]
Indices = NDArray[np.intp]
_INV_SQRT_TWO = math.sqrt(0.5)


def _vector(x: ArrayLike, n: int | None = None) -> Vector:
    """Check that the argument is a finite real vector of the requested length."""
    if np.iscomplexobj(x):
        raise ValueError("A real vector is required.")
    v = np.asarray(x, dtype=np.float64)
    if v.ndim != 1 or (n is not None and v.size != n):
        raise ValueError("Expected a one-dimensional vector of the correct length.")
    if not np.all(np.isfinite(v)):
        raise ValueError("Vector entries must be finite.")
    return v


def _hartley(x: Vector) -> Vector:
    """Apply the orthonormal Hartley matrix using one real FFT."""
    f = np.fft.rfft(x)
    y = np.empty_like(x)
    y[:f.size] = f.real - f.imag
    mirror = f[1:x.size - f.size + 1][::-1]
    y[f.size:] = mirror.real + mirror.imag
    return y / math.sqrt(x.size)


def _double_frequency_imaginary(x: Vector) -> Vector:
    """Return Im(FFT(x))[2k mod m] using conjugate symmetry."""
    f = np.fft.rfft(x).imag
    k = (2 * np.arange(x.size)) % x.size
    return np.where(k < f.size, 1.0, -1.0) * f[np.minimum(k, x.size - k)]


class _Rotations:
    """Store an eigenbasis with a prescribed diagonal as rotations and a permutation.

    Parameters
    ----------
    values : numpy.ndarray
        Sorted descending eigenvalues scaled by the order of the block.
    target : numpy.ndarray
        Desired diagonal on the same scale, majorised by the values.

    Notes
    -----
    Targets are processed in decreasing order.  The high stack contains the
    active values above the target.  The unvisited tail starts at the low
    neighbour.  After emitting the high coordinate, the low neighbour is
    replaced by the residual and remains the head of the decreasing tail.
    Thus each slot is pushed and popped at most once.
    """

    def __init__(self, values: Vector, target: Vector) -> None:
        m = values.size
        self.permutation: Indices = np.empty(m, dtype=np.intp)
        self.diagonal = np.empty(m)
        self.pairs: list[tuple[int, int, float, float]] = []
        active = values.tolist()
        # Separate recurrences for choosing the rotations and measuring
        # their actual diagonals. Compensation matters for a single spike.
        remainder = [0.0] * m
        actual = active.copy()
        tolerance = 32 * m * np.finfo(float).eps * max(1.0, float(np.max(np.abs(target))))
        high: list[int] = []
        low = 0
        for row in np.argsort(-target, kind="stable"):
            b = float(target[row])
            while low < m and active[low] >= b:
                high.append(low)
                low += 1
            if not high:
                # The leading target can exceed its neighbour by round-off.
                pivot = low
                low += 1
            else:
                pivot = high.pop()
            self.permutation[row] = pivot
            hi = active[pivot]
            if low == m or hi <= b:
                # Equality requires no rotation. The final slot also
                # absorbs any discrepancy between the accumulated traces.
                if abs(hi - b) > tolerance:
                    raise ArithmeticError("No bracketing pair within the rounding tolerance.")
                self.diagonal[row] = actual[pivot]
                continue
            lo = active[low]
            c = math.sqrt((b - lo) / (hi - lo))
            s = math.sqrt((hi - b) / (hi - lo))
            self.pairs.append((pivot, low, c, s))
            self.diagonal[row] = c * c * actual[pivot] + s * s * actual[low]
            actual[low] = s * s * actual[pivot] + c * c * actual[low]
            terms = (hi, lo, -b, remainder[pivot], remainder[low])
            active[low] = math.fsum(terms)
            remainder[low] = math.fsum((*terms, -active[low]))

    def forward(self, x: Vector) -> Vector:
        """Apply the eigenbasis to a vector of spectral coefficients."""
        y = x.tolist()
        for i, j, c, s in self.pairs:
            y[i], y[j] = c * y[i] + s * y[j], -s * y[i] + c * y[j]
        return np.asarray(y)[self.permutation]

    def transpose(self, x: Vector) -> Vector:
        """Apply the transposed eigenbasis by reversing all rotations."""
        buf = np.empty_like(x)
        buf[self.permutation] = x
        y = buf.tolist()
        for i, j, c, s in reversed(self.pairs):
            y[i], y[j] = c * y[i] - s * y[j], s * y[i] + c * y[j]
        return np.asarray(y)


class AdaptiveSchurOperator:
    """Construct an implicit symmetric matrix for a Suleĭmanova list.

    Parameters
    ----------
    lambdas : array_like
        The first entry must be 1. The remaining entries must be non-positive,
        with absolute sum at most 1. The order must be at least 2.

    Attributes
    ----------
    n : int
        Matrix order.

    Notes
    -----
    The orthogonal basis depends on the spectrum. In order 2m the two
    blocks contain the even and odd indices of the sorted list, counting
    the Perron eigenvalue as index 0. In order 2m+1 the least weight is
    first reserved for the extra column. The even block uses a Hartley
    transform. The odd block uses at most m-1 Schur–Horn rotations.

    All admissible inputs in even dimensions produce a doubly stochastic
    matrix in exact arithmetic. In odd dimensions a trace of at least 1/n
    suffices. Below that threshold, check the sign of the least entry.
    Numerical measurements near zero are subject to round-off. An input
    trace as small as minus 64 binary64 machine epsilons is allowed to
    accommodate rounding in normalised weights. No entry is clipped.

    Examples
    --------
    >>> op = AdaptiveSchurOperator([1.0, -0.75, -0.25, 0.0])
    >>> np.allclose(op.matvec(np.ones(4)), 1.0)
    True
    >>> abs(op.min_entry()) < 1e-14
    True
    """

    def __init__(self, lambdas: ArrayLike) -> None:
        lam = _vector(lambdas)
        self.n = int(lam.size)
        if self.n < 2 or lam[0] != 1.0 or np.any(lam[1:] > 0) or np.any(lam[1:] < -1):
            raise ValueError("Expected (1, lambda_1, ...) with other entries in [-1, 0].")
        self._spectrum = lam.copy()
        self._spectrum[1:].sort(kind="stable")
        self.trace = math.fsum(self._spectrum)
        if self.trace < -64.0 * np.finfo(float).eps:
            raise ValueError("The sum of the eigenvalues must be non-negative.")
        m = self.n // 2
        self._m = m
        self._a = math.sqrt(2 * m / self.n)
        self._b = 1.0 / math.sqrt(self.n)
        even = -self._spectrum[:2 * m:2]
        even[0] = 0.0
        odd = -self._spectrum[1:2 * m:2]
        imag = _double_frequency_imaginary(even)
        # Work with m times the diagonals to avoid rounding very small
        # prescribed entries before computing rotation coefficients.
        self._rotations = _Rotations(m * odd, math.fsum(odd) + imag)
        scaled_loss = math.fsum(even) - imag + self._rotations.diagonal
        if self.n % 2:
            z = -self._spectrum[-1]
            self._diag = np.empty(self.n)
            self._diag[:-1] = np.tile(
                1.0 - z / (2 * m) - self.n / (2 * m) * scaled_loss, 2
            )
            self._diag[-1] = 1.0 - (2 * m) * z
        else:
            self._diag = np.tile(1.0 - scaled_loss, 2)

    @property
    def assigned_spectrum(self) -> Vector:
        """Return the eigenvalues in the order used by the transforms.

        Returns
        -------
        numpy.ndarray
            A copy of the sorted list, Perron eigenvalue first.
        """
        return self._spectrum.copy()

    @property
    def rotation_count(self) -> int:
        """Count non-trivial steps in the Schur–Horn construction.

        Returns
        -------
        int
            Number of stored plane rotations.
        """
        return len(self._rotations.pairs)

    def analyse(self, x: ArrayLike) -> Vector:
        """Apply the transposed orthogonal matrix.

        Parameters
        ----------
        x : array_like
            Vector in the original coordinates.

        Returns
        -------
        numpy.ndarray
            Spectral coefficients in the order of the assigned spectrum.
        """
        v = _vector(x, self.n)
        m = self._m
        top, bottom = v[:m], v[m:2 * m]
        y = np.empty(self.n)
        y[:2 * m:2] = _hartley((top + bottom) * _INV_SQRT_TWO)
        y[1:2 * m:2] = self._rotations.transpose((top - bottom) * _INV_SQRT_TWO)
        if self.n % 2:
            y[0], y[-1] = self._a * y[0] + self._b * v[-1], self._b * y[0] - self._a * v[-1]
        return y

    def synthesise(self, coefficients: ArrayLike) -> Vector:
        """Apply the orthogonal matrix.

        Parameters
        ----------
        coefficients : array_like
            Coefficients in the order of the assigned spectrum.

        Returns
        -------
        numpy.ndarray
            Vector in the original coordinates.
        """
        x = _vector(coefficients, self.n)
        m = self._m
        y = np.empty(self.n)
        even = x[:2 * m:2].copy()
        if self.n % 2:
            even[0] = self._a * x[0] + self._b * x[-1]
            y[-1] = self._b * x[0] - self._a * x[-1]
        u = _hartley(even)
        v = self._rotations.forward(x[1:2 * m:2])
        y[:m] = (u + v) * _INV_SQRT_TWO
        y[m:2 * m] = (u - v) * _INV_SQRT_TWO
        return y

    def matvec(self, x: ArrayLike) -> Vector:
        """Apply the symmetric matrix without forming it.

        Parameters
        ----------
        x : array_like
            Real vector of length n.

        Returns
        -------
        numpy.ndarray
            Product of the constructed matrix with the input vector.
        """
        return self.synthesise(self._spectrum * self.analyse(x))

    def scaled_diagonal(self) -> Vector:
        """Return n times the diagonal computed from the actual rotations.

        Returns
        -------
        numpy.ndarray
            Reconstructed diagonal, scaled to be comparable across orders.
        """
        return self._diag.copy()

    def scaled_min_entry(self) -> float:
        """Find the global minimum from the diagonal.

        Returns
        -------
        float
            Least entry multiplied by the dimension.
        """
        return float(self._diag.min())

    def min_entry(self) -> float:
        """Find the least entry from the reconstructed diagonal.

        Returns
        -------
        float
            Minimum over the entire matrix, in the original scale.
        """
        return self.scaled_min_entry() / self.n

    def scaled_lower_bound(self) -> float:
        """Compute the bound using only the dimension and trace.

        Returns
        -------
        float
            Guaranteed lower bound on n times the minimum entry, in exact
            arithmetic. For odd n, the smallest weight gives an additional
            non-negative term.
        """
        if self.n % 2:
            return (self.n * self.trace - 1.0) / (self.n - 1)
        return self.trace
