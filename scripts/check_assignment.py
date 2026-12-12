"""Reproduce the adaptive Schur–Horn checks, including sharp boundary spectra.

The default run writes a small example to build/assignment. For the paper,
set OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 and pass --full. Large cases
use matrix-free products only. No timing includes generation of the inputs.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sdiep_schur.assignment import AdaptiveSchurOperator
from sdiep_schur.matrix_free import SchurOperator

SEED = 20261212
CASES = ("dirichlet", "spike", "step", "flat")
Row = dict[str, int | float | str]


def spectrum(n: int, case: str, rng: np.random.Generator) -> NDArray[np.float64]:
    """Generate an ordered input at the dimension-dependent trace threshold.

    Parameters
    ----------
    n : int
        Matrix order.
    case : str
        Dirichlet(1) mass, a single spike, equal weights on a prefix or
        equal weights on the whole tail. The obstruction case uses n=3.
    rng : numpy.random.Generator
        Independent random stream for the current case.

    Returns
    -------
    numpy.ndarray
        A spectrum starting with 1. Negative weights start at index 1.
    """
    mass = 1.0 - 1.0 / n if n % 2 else 1.0
    lam = np.zeros(n)
    lam[0] = 1.0
    if case == "dirichlet":
        draws = rng.exponential(size=n - 1)
        lam[1:] = -(mass / math.fsum(draws)) * draws
    elif case == "obstruction":
        lam[-1] = -0.7
    else:
        count = {"spike": 1, "step": max(1, n // 3), "flat": n - 1}[case]
        lam[1:count + 1] = -(mass / count)
    return lam


def check(n: int, case: str) -> Row:
    """Check reconstruction, orthogonality and independent matrix products.

    Parameters
    ----------
    n : int
        Matrix order.
    case : str
        Test family as in the spectrum generator.

    Returns
    -------
    dict
        Numerical diagnostics and wall times for the current case.
    """
    case_id = (*CASES, "obstruction").index(case)
    rng = np.random.default_rng([SEED, n, case_id])
    lam = spectrum(n, case, rng)
    t0 = perf_counter()
    op = AdaptiveSchurOperator(lam)
    setup = perf_counter() - t0
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    t0 = perf_counter()
    px = op.matvec(x)
    apply_time = perf_counter() - t0
    py = op.matvec(y)
    norm_x = np.linalg.norm(x)
    sym = abs(x @ py - y @ px) / (norm_x * np.linalg.norm(y))
    rows = np.max(np.abs(op.matvec(np.ones(n)) - 1.0))
    roundtrip = np.linalg.norm(op.synthesise(op.analyse(x)) - x) / norm_x
    z = float(-lam[1:].max()) if n % 2 else 0.0
    theoretical = op.scaled_lower_bound() + z
    target = np.full(n, theoretical)
    if n % 2:
        target[-1] = 1.0 - (n - 1) * z
    diagonal = op.scaled_diagonal()
    errors = np.abs(diagonal - target)
    # Recover independently selected entries from actual matrix-vector products.
    probes = sorted({0, n - 1, int(np.argmax(errors))})
    probe_error = 0.0
    e = np.zeros(n)
    for i in probes:
        e[i] = 1.0
        probe_error = max(probe_error, float(abs(n * op.matvec(e)[i] - target[i])))
        e[i] = 0.0
    dense_error: float | str = ""
    if n <= 64:
        p = np.column_stack([op.matvec(u) for u in np.eye(n)])
        dense_error = float(np.max(np.abs(np.linalg.eigvalsh(p) - np.sort(lam))))
        np.testing.assert_allclose(n * p.min(), theoretical, atol=1e-12)
        np.testing.assert_allclose(np.diag(p) * n, diagonal, atol=1e-12)
        np.testing.assert_allclose(p, p.T, atol=1e-13)
        if dense_error > 1e-12:
            raise ArithmeticError("The dense eigenvalue check failed.")
    if max(rows, sym, roundtrip) > 1e-11 or max(errors.max(), probe_error) > 1e-8:
        raise ArithmeticError(f"Unexpected numerical error for n={n}, case={case}.")
    if case != "obstruction" and op.scaled_min_entry() < -1e-8:
        raise ArithmeticError("The boundary realisation failed.")
    return {
        "n": n, "case": case, "trace": op.trace, "min_weight": z,
        "rotations": op.rotation_count, "setup_s": setup, "matvec_s": apply_time,
        "canonical_scaled_min": n * SchurOperator(lam, "canonical").min_entry(),
        "predicted_scaled_min": theoretical, "adaptive_scaled_min": op.scaled_min_entry(),
        "scaled_diag_err_inf": float(errors.max()), "scaled_probe_err": probe_error,
        "row_sum_err_inf": float(rows), "symmetry_residual": float(sym),
        "relative_roundtrip_err": float(roundtrip), "dense_eigenvalue_err": dense_error,
    }


def main() -> None:
    """Run the selected examples, leaving the published CSV intact in demo mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Include orders up to 1,000,001.")
    parser.add_argument("--out-dir", type=Path, help="Override the result directory.")
    args = parser.parse_args()
    directory = args.out_dir or ROOT / ("data" if args.full else "build/assignment")
    directory.mkdir(parents=True, exist_ok=True)
    orders = [2, 3, 4, 5, 6, 9, 12, 31, 64, 1000, 1001]
    if args.full:
        orders.extend([10_000, 10_001, 100_000, 100_001, 1_000_000, 1_000_001])
    records = [check(3, "obstruction")]
    for n in orders:
        records.extend(check(n, case) for case in CASES)
        print(f"Verified order {n}", flush=True)
    path = directory / "exp10_assignment.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if args.full and args.out_dir is None:
        paper_data = ROOT / "paper" / "data"
        paper_data.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, paper_data / path.name)
    print(path)


if __name__ == "__main__":
    main()
