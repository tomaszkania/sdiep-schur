"""Dense reference checks and regression tests for the two matrix-free methods."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sdiep_schur.bases import CycleBasis, PhaseOptimisedCycleBasis, WalshHadamardBasis
from sdiep_schur.matrix_free import Basis, SchurOperator, fwht


@pytest.mark.parametrize(
    "basis,cls,orders",
    [
        ("walsh", WalshHadamardBasis, [2, 4, 8, 16, 32]),
        ("canonical", CycleBasis, list(range(2, 20))),
        ("phase", PhaseOptimisedCycleBasis, list(range(2, 20))),
    ],
)
def test_against_dense(basis: Basis, cls: type, orders: list[int]) -> None:
    """Compare every kernel entry, each product, the minimum and PageRank."""
    rng = np.random.default_rng(42)
    for n in orders:
        q = cls.create(n).Q
        lam = np.r_[1.0, -0.4 * rng.dirichlet(np.ones(n - 1))]
        v = rng.dirichlet(np.ones(n))
        op = SchurOperator(lam, basis)
        p = (q * lam) @ q.T
        k, l = np.indices(p.shape)
        kernels = op.kernels()
        if basis == "walsh":
            recovered = kernels[0][k ^ l]
        else:
            recovered = kernels[0][(k - l) % n] + kernels[1][(k + l) % n]
        np.testing.assert_allclose(recovered, p, atol=1e-14)
        np.testing.assert_allclose(op.matvec(v), p @ v, atol=1e-14)
        assert abs(op.min_entry() - p.min()) < 1e-14
        assert abs(op.kernel_minimum() - p.min()) < 1e-14
        for c in (0.0, 0.85, 0.95):
            direct = np.linalg.solve(np.eye(n) - c * p, (1 - c) * v)
            np.testing.assert_allclose(op.pagerank(v, c), direct, atol=1e-13, rtol=0)
        np.testing.assert_allclose(op.pagerank(v, 1), np.full(n, 1 / n))


@pytest.mark.parametrize("n", [7, 8, 9, 10, 11, 12])
def test_general_spectra(n: int) -> None:
    """Exercise off-diagonal minima and the even-order parity constraint."""
    rng = np.random.default_rng(n)
    for basis, cls in (("canonical", CycleBasis), ("phase", PhaseOptimisedCycleBasis)):
        q = cls.create(n).Q
        for _ in range(10):
            lam = np.r_[1.0, rng.random(n - 1)]
            p = (q * lam) @ q.T
            assert np.min(p) < np.min(np.diag(p))
            op = SchurOperator(lam, basis)
            assert abs(op.min_entry() - np.min(p)) < 1e-13


def test_pagerank_spike_assignment() -> None:
    """A signed cycle realisation must be rejected before the iteration."""
    n = 64
    lam = np.r_[1.0, -0.8, np.full(n - 2, -0.05 / (n - 2))]
    v = np.full(n, 1 / n)
    signed = SchurOperator(lam, "phase")
    assert signed.min_entry() < 0
    with pytest.raises(ValueError, match="non-negative"):
        signed.pagerank(v)
    lam[1], lam[-1] = lam[-1], lam[1]
    stochastic = SchurOperator(lam, "phase")
    assert n * stochastic.min_entry() >= 0.1
    np.testing.assert_allclose(stochastic.pagerank(v), v)


def test_periodic_chain() -> None:
    """Teleportation gives a unique fixed point for the alternating chain."""
    op = SchurOperator([1, -1], "walsh")
    v = np.array([1.0, 0.0])
    np.testing.assert_allclose(op.pagerank(v, 0.5), [2 / 3, 1 / 3])
    with pytest.raises(ValueError, match="contraction"):
        op.pagerank(v, 1)


def test_fwht_and_invalid_inputs() -> None:
    """Verify normalisation, data ownership and basic input checks."""
    x = np.arange(16)
    np.testing.assert_array_equal(fwht(fwht(x)), 16 * x)
    with pytest.raises(ValueError):
        fwht([1, 2, 3])
    for lam in ([1], [1, np.nan], [1, 1j], [0, 1], [1, 2, 3]):
        with pytest.raises(ValueError):
            SchurOperator(lam, "walsh")
    lam = np.array([1, -0.75])
    op = SchurOperator(lam, "walsh")
    lam[1] = 0
    assert op.min_entry() == pytest.approx(0.125)
    with pytest.raises(ValueError):
        op.matvec([1])
    with pytest.raises(ValueError):
        op.pagerank([1, 0], 1.1)
    with pytest.raises(ValueError):
        op.pagerank([2, -1])


def test_quick_experiments(tmp_path: Path) -> None:
    """Check that the small CLI run is independent of working directory."""
    script = ROOT / "scripts" / "large_scale_experiments.py"
    subprocess.run(
        [sys.executable, str(script), "--out-dir", str(tmp_path)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    with (tmp_path / "exp9_pagerank.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    for row in rows:
        assert float(row["n_min_P"]) >= 0.1
        assert float(row["direct_residual"]) < 1e-12
        assert int(row["iterations"]) <= int(row["bound"])
        assert abs(float(row["observed_rate"]) - float(row["predicted_rate"])) < 1e-5
