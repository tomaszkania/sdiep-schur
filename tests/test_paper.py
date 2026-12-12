"""Quantifier, sharpness and independent formula checks for the paper."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sdiep_schur import AdaptiveSchurOperator, SchurOperator, trace_threshold


def test_order_guarantee() -> None:
    """Check that the largest trace threshold occurs in dimension three."""
    assert max(map(trace_threshold, range(2, 1_000))) == 1 / 3
    assert trace_threshold(10**6) == 0
    assert trace_threshold(10**6 + 1) == 1 / (10**6 + 1)
    with pytest.raises(ValueError):
        trace_threshold(1)
    with pytest.raises(TypeError):
        trace_threshold(3.2)  # type: ignore[arg-type]


@pytest.mark.parametrize("n", [3, 5, 7, 9, 15, 41])
def test_sharpness_given_minimum_weight(n: int) -> None:
    """Compare the construction against the optimal odd-order witness."""
    m = n - 1
    for z in [0.0, 0.3 / m, 0.9 / m]:
        trace = (1 - m * z) / n
        for trace_test in [0.0, trace, min(2 * trace, 1 - m * z)]:
            largest = 1 - trace_test - (m - 1) * z
            lam = np.r_[1.0, -largest, np.full(n - 2, -z)]
            op = AdaptiveSchurOperator(lam)
            upper = (1 + z) / n - z - (largest - z) / m
            assert op.min_entry() == pytest.approx(upper, abs=1e-14)
            if trace_test == trace:
                assert abs(op.min_entry()) < 1e-14


def test_one_below_threshold_list_with_two_outcomes() -> None:
    """Show why a failed adaptive assignment need not mean impossibility."""
    lam = np.array([1.0, -0.5, -0.5, 0, 0])
    assert AdaptiveSchurOperator(lam).scaled_min_entry() == pytest.approx(-0.25)
    valid = SchurOperator(lam, "phase")
    assert valid.min_entry() == pytest.approx(0.0, abs=1e-15)
    assert valid.kernel_minimum() == pytest.approx(0.0, abs=1e-15)


def test_diagonal_majorisation_on_step_spectra() -> None:
    """Check the extremal generators of the sorted cone independently."""
    rng = np.random.default_rng(42)
    for m in range(1, 21):
        grid = 2 * math.pi * np.outer(np.arange(m), np.arange(m)) / m
        u = (np.cos(grid) + np.sin(grid)) / math.sqrt(m)
        u[:, 1:] = u[:, rng.permutation(np.arange(1, m))]
        for r in range(1, 2 * m):
            diag = (u[:, 1 : 1 + r // 2] ** 2).sum(axis=1)
            b = r / m - diag
            target = np.minimum(np.arange(1, m + 1), (r + 1) // 2)
            assert np.all(np.cumsum(np.sort(b)[::-1]) <= target + 2e-13)
            assert b.sum() == pytest.approx(target[-1], abs=2e-13)
