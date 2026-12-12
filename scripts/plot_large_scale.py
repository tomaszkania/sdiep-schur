"""Draw the matrix-free timing and convergence figures from the recorded CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
STYLE = {
    "font.family": "STIXGeneral",
    "font.size": 10,
    "mathtext.fontset": "stix",
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#677582",
    "axes.linewidth": 0.65,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#dce1e6",
    "grid.linewidth": 0.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.15,
    "lines.linewidth": 1.4,
    "lines.markersize": 4.2,
    "pdf.fonttype": 42,
}
COLOURS = ("#005E96", "#CB5216", "#008066")
MARKERS = ("o", "s", "^")


def plot_timing(data_dir: Path, figure_dir: Path) -> None:
    """Compare the two minimum-entry checks on common logarithmic scales.

    Parameters
    ----------
    data_dir : Path
        Directory containing the kernel, diagonal and dense timing data.
    figure_dir : Path
        Existing directory for the output PDF.
    """
    samples = pd.read_csv(data_dir / "exp8_minentry.csv").sort_values("n")
    dense = pd.read_csv(data_dir / "exp8_dense_reference.csv").sort_values("n")
    families = ("walsh", "canonical", "phase")
    labels = ("Walsh–Hadamard", "Canonical cycle", "Optimised cycle")
    panels = (
        ("time_s", "Full kernels and minimum"),
        ("diagonal_time_s", "Minimum from the diagonal"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.19), sharex=True, sharey=True)
    for ax, (field, title) in zip(axes, panels, strict=True):
        for j, family in enumerate(families):
            df = samples[samples.basis == family]
            if df.empty or not np.all(np.isfinite(df[field]) & (df[field] > 0)):
                raise ValueError(f"Missing or invalid {field} timings for {family}")
            ax.loglog(
                df.n,
                df[field],
                marker=MARKERS[j],
                color=COLOURS[j],
                linestyle=("-", "--", "-.")[j],
                markerfacecolor="white",
                markeredgewidth=1.05,
                label=labels[j],
            )
        ax.set_title(title)
        ax.set_xlabel(r"Order $n$")
    axes[0].loglog(
        dense.n,
        dense.time_s,
        "x:",
        color="#323944",
        markersize=5,
        label="Dense (Walsh)",
    )
    axes[0].xaxis.set_major_locator(LogLocator(base=10, numticks=8))
    axes[0].minorticks_off()
    axes[0].set_ylabel("Elapsed time (s)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.subplots_adjust(left=0.105, right=0.98, bottom=0.255, top=0.89, wspace=0.12)
    fig.savefig(
        figure_dir / "fig_exp8_minentry_timing.pdf", metadata={"CreationDate": None}
    )
    plt.close(fig)


def order_label(n: int) -> str:
    """Format powers of two or ten in a figure title.

    Parameters
    ----------
    n : int
        Positive matrix order.

    Returns
    -------
    str
        A TeX fragment for the order.
    """
    for base in (10, 2):
        power = round(np.log(n) / np.log(base))
        if base**power == n:
            return f"{base}^{{{power}}}"
    return str(n)


def plot_pagerank(data_dir: Path, figure_dir: Path) -> None:
    """Draw the relative errors and the bounds for the largest orders.

    Parameters
    ----------
    data_dir : Path
        Directory containing the recorded PageRank error curves.
    figure_dir : Path
        Existing directory for the output PDF.

    Notes
    -----
    The experiments use a subdominant eigenvalue of modulus 0.8. Each
    theoretical bound is plotted until its first value at most 1e-10.
    """
    curves = pd.read_csv(data_dir / "exp9_pagerank_curves.csv").sort_values("k")
    panels = (("walsh", "Walsh–Hadamard"), ("phase", "Optimised cycle"))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.19), sharex=True, sharey=True)
    for ax, (family, title) in zip(axes, panels, strict=True):
        subset = curves[curves.basis == family]
        if subset.empty:
            raise ValueError(f"Missing convergence data for {family}")
        n = int(subset.n.max())
        for j, c in enumerate((0.85, 0.95, 1.0)):
            df = subset[(subset.n == n) & np.isclose(subset.c, c)]
            if df.empty or not np.all(np.isfinite(df.err) & (df.err > 0)):
                raise ValueError(
                    f"Missing or invalid errors for {family}, n={n}, c={c}"
                )
            rate = 0.8 * c
            k = np.arange(1 + int(np.ceil(np.log(1e-10) / np.log(rate))))
            ax.semilogy(k, rate**k, "--", color=COLOURS[j], linewidth=1.0)
            ax.semilogy(
                df.k,
                df.err,
                color=COLOURS[j],
                label=rf"$c={c:g}$",
                marker=MARKERS[j],
                markevery=[len(df) - 1],
            )
        ax.set_title(rf"{title}, $n={order_label(n)}$")
        ax.set_xlabel(r"Iteration $m$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.minorticks_off()
    axes[0].set_ylabel(r"Relative error in the $2$-norm")
    axes[0].set_yticks(10.0 ** np.arange(-10, 1, 2))
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#323944", linestyle="--", linewidth=1.0))
    labels.append(r"Bound $(0.8c)^m$")
    fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.subplots_adjust(left=0.115, right=0.98, bottom=0.255, top=0.89, wspace=0.12)
    fig.savefig(figure_dir / "fig_exp9_pagerank.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    """Read the recorded experiments and write both figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "data", help="Input CSV directory"
    )
    parser.add_argument("--figure-dir", type=Path, default=ROOT / "paper" / "figures")
    args = parser.parse_args()
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        plot_timing(args.out_dir, args.figure_dir)
        plot_pagerank(args.out_dir, args.figure_dir)


if __name__ == "__main__":
    main()
