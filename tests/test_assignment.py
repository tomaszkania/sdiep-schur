"""Dense and boundary checks for the adaptive realisation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sdiep_schur.assignment import AdaptiveSchurOperator


def _check_dense(lam: NDArray[np.float64]) -> None:
    """Compare the matrix-free implementation to a dense eigendecomposition."""
    op = AdaptiveSchurOperator(lam)
    n = op.n
    basis = np.eye(n)
    q = np.column_stack([op.synthesise(e) for e in basis])
    p = np.column_stack([op.matvec(e) for e in basis])
    assert op.rotation_count < n // 2
    np.testing.assert_allclose(q.T @ q, basis, atol=3e-14)
    np.testing.assert_allclose(q[:, 0], np.ones(n) / math.sqrt(n), atol=3e-14)
    np.testing.assert_array_equal(op.assigned_spectrum, np.r_[1.0, np.sort(lam[1:])])
    np.testing.assert_allclose(p, (q * op.assigned_spectrum) @ q.T, atol=3e-14)
    np.testing.assert_allclose(np.linalg.eigvalsh(p), np.sort(lam), atol=3e-14)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=3e-14)
    np.testing.assert_allclose(p, p.T, atol=3e-14)
    np.testing.assert_allclose(n * np.diag(p), op.scaled_diagonal(), atol=3e-14)
    np.testing.assert_allclose(p.min(), op.min_entry(), atol=3e-14)
    z = -lam[1:].max() if n % 2 else 0.0
    np.testing.assert_allclose(n * p.min(), op.scaled_lower_bound() + z, atol=3e-14)
    if op.scaled_lower_bound() >= -1e-14:
        assert p.min() >= -3e-14


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 17, 26, 31])
def test_steps_and_random_lists(n: int) -> None:
    """Exercise all step spectra at the sharp trace threshold and random lists."""
    mass = 1.0 - (1.0 / n if n % 2 else 0.0)
    rng = np.random.default_rng(20261212 + n)
    for count in range(1, n):
        lam = np.zeros(n)
        lam[0] = 1.0
        lam[-count:] = -mass / count
        _check_dense(lam)
    for deficit in (0.0, mass, 0.37, 1.0):
        _check_dense(np.r_[1.0, -deficit * rng.dirichlet(np.ones(n - 1))])


def test_odd_obstruction_and_uniform_tail() -> None:
    """The odd threshold is sharp, while a positive minimum weight can help."""
    op = AdaptiveSchurOperator([1.0, 0.0, -0.7])
    assert op.scaled_min_entry() == pytest.approx(-0.05)
    for n in (3, 5, 7, 31):
        op = AdaptiveSchurOperator(np.r_[1.0, np.full(n - 1, -1.0 / (n - 1))])
        assert op.scaled_lower_bound() < 0
        assert abs(op.scaled_min_entry()) <= 1e-14


def test_long_rotation_chain() -> None:
    """A rank-one loss probes accumulated rounding across many rotations."""
    n = 20_002
    x = np.zeros(n)
    x[:2] = (1.0, -1.0)
    op = AdaptiveSchurOperator(x)
    assert op.rotation_count == n // 2 - 1
    assert np.max(np.abs(op.scaled_diagonal())) < 1e-10
    v = np.random.default_rng(29).normal(size=n)
    np.testing.assert_allclose(op.synthesise(op.analyse(v)), v, atol=2e-13)


@pytest.mark.parametrize(
    "invalid",
    [
        [], [1.0], [1.0, 0.1], [1.0, -1.2], [1.0, -0.8, -0.4],
        [0.0, -1.0], [[1.0, -0.3]], [1.0, np.nan], [1.0, np.inf], [1.0, 1j],
    ],
)
def test_invalid_spectra(invalid: list[object]) -> None:
    """Reject malformed input before any transform is attempted."""
    with pytest.raises(ValueError):
        AdaptiveSchurOperator(invalid)


def test_validation_and_input_ownership() -> None:
    """Operator state is independent of the supplied array and returned copies."""
    lam = np.array([1.0, 0.0, -0.4, -0.6])
    op = AdaptiveSchurOperator(lam)
    lam[:] = 0.0
    op.assigned_spectrum[:] = 0.0
    np.testing.assert_array_equal(op.assigned_spectrum, [1.0, -0.6, -0.4, 0.0])
    for v in (np.ones(3), np.ones((4, 1)), np.full(4, np.nan), np.full(4, 1j)):
        with pytest.raises(ValueError):
            op.matvec(v)
