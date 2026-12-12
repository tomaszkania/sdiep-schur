"""Regression tests for the dense SDIEP experiments and bundled tables."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nla_application_experiments import consensus_error_curve, first_below
from sdiep_schur import (
    CycleBasis,
    PaleyHadamardBasis,
    PhaseOptimisedCycleBasis,
    WalshHadamardBasis,
    delta_cycle,
    delta_phase,
    dirichlet_suleimanova,
    sharpness_curve,
    success_rate_grid,
    wilson_interval,
)


def test_phase_improvement_exactly_in_orders_divisible_by_eight() -> None:
    """Check all congruence classes, including flat bases in small orders."""
    for n in range(2, 65):
        if n % 8 == 0:
            assert delta_phase(n) < delta_cycle(n)
        else:
            assert delta_phase(n) == delta_cycle(n)
        assert 0.0 <= delta_phase(n) < 0.5
        basis = PhaseOptimisedCycleBasis.create(n)
        np.testing.assert_allclose(basis.Q.T @ basis.Q, np.eye(n), atol=5e-14)
        assert 1.0 - 1.0 / basis.coherence() == pytest.approx(delta_phase(n), abs=1e-14)


@pytest.mark.parametrize("trace", [0.0, 0.05, 0.4, 1.0])
def test_flat_bases_have_constant_diagonal_and_minimum(trace: float) -> None:
    """Check Walsh and Paley realisations, including the trace-zero endpoint."""
    rng = np.random.default_rng(42)
    for basis in [WalshHadamardBasis.create(16), PaleyHadamardBasis.create(11)]:
        spectrum = dirichlet_suleimanova(basis.n, trace, rng=rng)
        matrix = basis.compute_P(spectrum)
        np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-14, rtol=0.0)
        np.testing.assert_allclose(matrix.diagonal(), trace / basis.n, atol=1e-15, rtol=0.0)
        assert matrix.min() == pytest.approx(trace / basis.n, abs=1e-15)
        np.testing.assert_allclose(np.linalg.eigvalsh(matrix), np.sort(spectrum), atol=1e-14)


def test_sharpness_curve_uses_admissible_spectra_and_includes_root(tmp_path: Path) -> None:
    """Check the entire sampled curve against the affine identity."""
    df = sharpness_curve(tmp_path, n_test=12)
    root = df["t_star"].iloc[0]
    assert root == pytest.approx(delta_cycle(12) - 1)
    assert df["t"].between(-1.0, 0.0).all()
    assert (df["t"] == root).sum() == 1
    np.testing.assert_allclose(df["min_entry"], (1.0 - df["t"] / root) / 12, atol=1e-15)


def test_seeded_grid_and_wilson_endpoints(tmp_path: Path) -> None:
    """Reproduce the first reported cell and check the boundary intervals."""
    df = success_rate_grid(tmp_path, n_values=(8,), trace_resolution=2, seed=42)
    assert df.iloc[0]["rate"] == 0.8
    assert (df["ci_lower"] <= df["rate"]).all()
    assert (df["ci_upper"] >= df["rate"]).all()
    assert (df.loc[df["basis"].isin(["Paley", "Walsh"]), "rate"] == 1.0).all()
    assert wilson_interval(0, 2000)[0] == 0.0
    assert wilson_interval(2000, 2000)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_consensus_data_and_spectral_bound() -> None:
    """Reproduce the plotted errors and ensure the reference starts at one."""
    n = 24
    spectrum = np.zeros(n)
    spectrum[:2] = [1.0, -0.505]
    assert CycleBasis.create(n).min_entry(spectrum) < 0
    matrix = PhaseOptimisedCycleBasis.create(n).compute_P(spectrum)
    assert matrix.min() > 0
    initial = np.random.default_rng(20260525).normal(size=n)
    errors = consensus_error_curve(matrix, initial, steps=40)
    assert first_below(errors, 1e-6) == 17
    bound = 0.505 ** np.arange(41)
    assert np.all(errors <= bound + 1e-14)
    np.testing.assert_allclose(errors[1:], errors[1] * bound[:-1], atol=1e-14)
    saved = pd.read_csv(ROOT / "data" / "exp7_consensus_curve.csv")
    np.testing.assert_allclose(saved["relative_disagreement"], errors, atol=1e-14)
    np.testing.assert_allclose(saved["spectral_reference"], bound, atol=1e-15)
