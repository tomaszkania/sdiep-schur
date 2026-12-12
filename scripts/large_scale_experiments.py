"""Reproduce the matrix-free experiments with fixed, independently seeded cases.

Run the small examples with python scripts/large_scale_experiments.py.
For the published run, execute the following from the repository root on Linux.
The C++ transform is optional. Omit --fwht-lib to use the NumPy implementation.

g++ -O3 -march=native -std=c++17 -fPIC -shared scripts/fwht.cpp -o fwht.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/large_scale_experiments.py --full --fwht-lib ./fwht.so
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sdiep_schur.bases import CycleBasis, PhaseOptimisedCycleBasis, WalshHadamardBasis
from sdiep_schur.matrix_free import Basis, SchurOperator, Transform, Vector, fwht
from sdiep_schur.theory import delta_cycle, delta_phase

SEED = 20261212
TOL = 1e-10
Row = dict[str, str | float | int | bool]


def native_transform(path: Path) -> Transform:
    """Load the optionally compiled, in-place Walsh transform.

    Parameters
    ----------
    path : Path
        Explicit path to a shared library compiled from fwht.cpp.

    Returns
    -------
    callable
        Copying wrapper with the same contract as the NumPy transform.
    """
    routine = ctypes.CDLL(str(path.resolve())).sdiep_fwht
    routine.argtypes = [
        np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS"),
        ctypes.c_size_t,
    ]
    routine.restype = None

    def apply(x: Vector) -> Vector:
        """Copy the input to a contiguous vector and transform it in place."""
        y = np.array(x, order="C", dtype=np.float64, copy=True)
        if y.ndim != 1 or y.size == 0 or y.size & (y.size - 1):
            raise ValueError("Expected a vector of length a power of two.")
        routine(y, y.size)
        return y

    check = np.random.default_rng(SEED).normal(size=16384)
    np.testing.assert_array_equal(apply(check), fwht(check))
    return apply


def write_csv(path: Path, rows: list[Row]) -> None:
    """Write all accumulated rows with a stable header and decimal precision."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pagerank_case(op: SchurOperator, v: Vector, c: float) -> tuple[Row, list[Row]]:
    """Compare iteration from v with direct spectral filtering.

    Parameters
    ----------
    op : SchurOperator
        The non-negative transition matrix.
    v : numpy.ndarray
        A normalised personalisation vector.
    c : float
        Damping parameter or 1 for the consensus control.

    Returns
    -------
    tuple
        Summary statistics and the sequence of relative errors.
    """
    n = op.n
    rho = float(np.abs(op.lambdas[1:]).max())
    scaled_min = op.min_entry() * n
    if scaled_min < 0.1 - 1e-12:
        raise ArithmeticError("The non-negativity check failed.")
    start = perf_counter()
    xstar = op.pagerank(v, c)
    direct = perf_counter() - start
    b = (1 - c) * v
    norm = np.linalg.norm
    residual = float(norm(xstar - c * op.matvec(xstar) - b) / norm(xstar))
    if residual > 1e-12 or xstar.min() < 0 or abs(xstar.sum() - 1) > 1e-12:
        raise ArithmeticError("The reference solution failed its checks.")
    x = v.copy()
    errors = [float(norm(x - xstar))]
    bound = math.ceil(math.log(TOL) / math.log(c * rho))
    start = perf_counter()
    while errors[-1] > TOL * errors[0]:
        x = c * op.matvec(x) + b
        errors.append(float(norm(x - xstar)))
        if len(errors) > bound + 2:
            raise ArithmeticError("Power iteration failed to converge as expected.")
    elapsed = perf_counter() - start
    m = len(errors) - 1
    k0 = m // 2
    rate = (errors[m] / errors[k0]) ** (1 / (m - k0))
    summary: Row = {
        "basis": op.basis,
        "n": n,
        "T": 0.15,
        "r": rho,
        "c": c,
        "n_min_P": scaled_min,
        "predicted_rate": c * rho,
        "observed_rate": rate,
        "iterations": m,
        "bound": bound,
        "direct_s": direct,
        "iteration_s": elapsed,
        "time_per_iter_s": elapsed / m,
        "direct_residual": residual,
        "n_min_xstar": float(n * xstar.min()),
        "sum_xstar": float(xstar.sum()),
    }
    curve: list[Row] = [
        {"basis": op.basis, "n": n, "c": c, "k": k, "err": e / errors[0]}
        for k, e in enumerate(errors)
    ]
    return summary, curve


def pagerank(out: Path, full: bool, transform: Transform) -> None:
    """Generate certified stochastic PageRank examples and convergence curves."""
    cases: list[tuple[Basis, int]] = (
        [
            ("walsh", 2**16),
            ("walsh", 2**20),
            ("walsh", 2**24),
            ("phase", 10**5),
            ("phase", 10**6),
            ("phase", 10**7),
        ]
        if full
        else [("walsh", 1024), ("phase", 1000)]
    )
    rows: list[Row] = []
    curves: list[Row] = []
    for basis, n in cases:
        rng = np.random.default_rng([SEED, 9, n])
        lam = np.empty(n)
        lam[0] = 1.0
        # The alternating eigenvector is exactly flat in both bases.
        other = -0.05 * rng.dirichlet(np.ones(n - 2))
        if basis == "walsh":
            lam[1], lam[2:] = -0.8, other
        else:
            lam[-1], lam[1:-1] = -0.8, other
        del other
        op = SchurOperator(lam, basis, transform=transform)
        del lam
        v = rng.random(n)
        v /= v.sum()
        for c in (0.85, 0.95, 1.0):
            summary, curve = pagerank_case(op, v, c)
            rows.append(summary)
            curves.extend(curve)
            print(summary, flush=True)
            write_csv(out / "exp9_pagerank.csv", rows)
            write_csv(out / "exp9_pagerank_curves.csv", curves)
        del op, v


def validation(out: Path, transform: Transform) -> None:
    """Compare every dense product, kernel and minimum on small cases."""
    rows: list[Row] = []
    for n in (12, 16, 24, 31, 64):
        rng = np.random.default_rng([SEED, 80, n])
        lam = np.r_[1.0, -0.55, -0.25 * rng.dirichlet(np.ones(n - 2))]
        x = rng.standard_normal(n)
        families: dict[Basis, type] = {
            "canonical": CycleBasis,
            "phase": PhaseOptimisedCycleBasis,
        }
        if n & (n - 1) == 0:
            families["walsh"] = WalshHadamardBasis
        for basis, cls in families.items():
            q = cls.create(n).Q
            p = (q * lam) @ q.T
            op = SchurOperator(lam, basis, transform=transform)
            k, l = np.indices((n, n))
            kernels = op.kernels()
            recovered = (
                kernels[0][k ^ l]
                if basis == "walsh"
                else kernels[0][(k - l) % n] + kernels[1][(k + l) % n]
            )
            errors = {
                "matvec_err": float(np.max(np.abs(op.matvec(x) - p @ x))),
                "kernel_err": float(np.max(np.abs(p - recovered))),
                "minentry_err": abs(op.kernel_minimum() - float(p.min())),
                "diagonal_err": abs(op.min_entry() - float(p.min())),
                "orth_err": float(np.max(np.abs(q.T @ q - np.eye(n)))),
            }
            if max(errors.values()) > 1e-12:
                raise ArithmeticError("Dense cross-check failed.")
            rows.append(dict(n=n, basis=basis, **errors))
    write_csv(out / "exp8_validation.csv", rows)


def best_of_three(run: Callable[[], float]) -> tuple[float, float]:
    """Return a minimum entry and the fastest of three complete calls.

    Parameters
    ----------
    run : callable
        Zero-argument function returning the least entry.

    Returns
    -------
    tuple
        Minimum entry and elapsed wall time in seconds.
    """
    fastest = math.inf
    for _ in range(3):
        start = perf_counter()
        minimum = run()
        fastest = min(fastest, perf_counter() - start)
    return minimum, fastest


def sweep_spectrum(n: int, basis: Basis) -> Vector:
    """Sample a list of trace 0.05, matching sine/cosine assignments by frequency."""
    rng = np.random.default_rng([SEED, 8, n])
    lam = np.r_[1.0, -0.95 * rng.dirichlet(np.ones(n - 1))]
    if basis == "canonical":
        # Convert the phase ordering into Hartley order without changing
        # the values assigned to corresponding sine and cosine columns.
        m = (n - 1) // 2
        paired = lam.copy()
        paired[1 : m + 1] = lam[1 : 2 * m + 1 : 2]
        paired[: n - m - 1 : -1] = lam[2 : 2 * m + 1 : 2]
        if n % 2 == 0:
            paired[n // 2] = lam[-1]
        return paired
    return lam


def sweep_case(n: int, basis: Basis, transform: Transform) -> Row:
    """Measure two independent minimum-entry checks, including operator setup."""
    lam = sweep_spectrum(n, basis)

    def build() -> SchurOperator:
        """Create a fresh operator to avoid reusing cached minima."""
        return SchurOperator(lam, basis, transform=transform)

    minimum, elapsed = best_of_three(lambda: build().kernel_minimum())
    diagonal, dt = best_of_three(lambda: build().min_entry())
    if abs(diagonal - minimum) * n > 1e-11:
        raise ArithmeticError("Full and diagonal minima disagree.")
    op = build()
    rng = np.random.default_rng([SEED, 81, n])
    x, y = rng.standard_normal((2, n))
    norm = np.linalg.norm
    symmetry = abs(y @ op.matvec(x) - x @ op.matvec(y)) / (norm(x) * norm(y))
    rowsum = float(np.max(np.abs(op.matvec(np.ones(n)) - 1)))
    threshold = {"walsh": 0.0, "phase": delta_phase(n), "canonical": delta_cycle(n)}[
        basis
    ]
    return {
        "basis": basis,
        "n": n,
        "T": 0.05,
        "n_min_entry": n * minimum,
        "n_diagonal_min": n * diagonal,
        "lower_bound": 1 - 0.95 / (1 - threshold),
        "time_s": elapsed,
        "diagonal_time_s": dt,
        "sym_res": float(symmetry),
        "rowsum_res": rowsum,
    }


def minimum_sweep(out: Path, full: bool, transform: Transform) -> None:
    """Benchmark kernel, diagonal and dense minimum-entry computations."""
    rows: list[Row] = []
    powers = range(10, 25, 2) if full else (8, 10, 12, 14)
    decimals = range(3, 8) if full else (2, 3, 4)
    cases: list[tuple[Basis, int]] = [("walsh", 2**k) for k in powers]
    for k in decimals:
        cases.extend([("canonical", 10**k), ("phase", 10**k)])
    for basis, n in cases:
        row = sweep_case(n, basis, transform)
        rows.append(row)
        print(row, flush=True)
        write_csv(out / "exp8_minentry.csv", rows)
    dense: list[Row] = []
    for n in (256, 512, 1024, 2048, 4096) if full else (64, 128, 256):
        lam = sweep_spectrum(n, "walsh")
        q = WalshHadamardBasis.create(n).Q
        mn, elapsed = best_of_three(lambda q=q, lam=lam: float(((q * lam) @ q.T).min()))
        dense.append({"n": n, "time_s": elapsed, "n_min_entry": n * mn})
        del q
    write_csv(out / "exp8_dense_reference.csv", dense)


def repair(out: Path, full: bool) -> None:
    """Test uniform teleportation at and around the worst-case threshold."""
    n = 10**6 if full else 1000
    r = 0.6
    m = 1 / (1 - delta_phase(n))
    critical = 1 / (r * m)
    rows: list[Row] = []
    for c in (0.7, 0.75, 0.8, 0.82, 0.83, critical, 0.84, 0.85, 0.9, 1.0):
        lam = np.zeros(n)
        # With phi_1 = pi/n, the first cosine column attains M at k=0.
        lam[0], lam[2] = 1.0, -c * r
        observed = n * SchurOperator(lam, "phase").kernel_minimum()
        predicted = 1 - c * r * m
        if abs(observed - predicted) > 1e-12:
            raise ArithmeticError("Uniform teleportation prediction failed.")
        rows.append(
            {
                "n": n,
                "r": r,
                "c": c,
                "T_c": 1 - c * r,
                "n_min_G": observed,
                "predicted": predicted,
                "nonnegative": c <= critical,
                "c_star": critical,
            }
        )
    write_csv(out / "exp9_teleportation_repair.csv", rows)


def main() -> None:
    """Parse command-line options and generate the requested data sets."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--full", action="store_true", help="Run the full published sizes."
    )
    parser.add_argument(
        "--only",
        choices=["all", "validate", "min", "repair", "pagerank"],
        default="all",
    )
    parser.add_argument(
        "--out-dir", type=Path, help="Defaults to data (full) or build/quick."
    )
    parser.add_argument(
        "--paper-data-dir", type=Path, help="Optional second copy of the CSVs."
    )
    parser.add_argument(
        "--fwht-lib", type=Path, help="Compiled shared library from fwht.cpp."
    )
    args = parser.parse_args()
    out = args.out_dir or ROOT / ("data" if args.full else "build/quick")
    out.mkdir(parents=True, exist_ok=True)
    transform = native_transform(args.fwht_lib) if args.fwht_lib else fwht
    if args.only in ("all", "validate"):
        validation(out, transform)
    if args.only in ("all", "min"):
        minimum_sweep(out, args.full, transform)
    if args.only in ("all", "repair"):
        repair(out, args.full)
    if args.only in ("all", "pagerank"):
        pagerank(out, args.full, transform)
    paper_data = args.paper_data_dir
    if paper_data is None and args.full and args.out_dir is None:
        paper_data = ROOT / "paper" / "data"
    if paper_data is not None and paper_data.resolve() != out.resolve():
        paper_data.mkdir(parents=True, exist_ok=True)
        outputs = {
            "validate": ("exp8_validation.csv",),
            "min": ("exp8_minentry.csv", "exp8_dense_reference.csv"),
            "repair": ("exp9_teleportation_repair.csv",),
            "pagerank": ("exp9_pagerank.csv", "exp9_pagerank_curves.csv"),
        }
        for key, names in outputs.items():
            if args.only in ("all", key):
                for name in names:
                    shutil.copy2(out / name, paper_data / name)


if __name__ == "__main__":
    main()
