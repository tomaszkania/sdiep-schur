"""Plotting helpers for the SDIEP experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .theory import delta_cycle, delta_phase


def plot_coherence(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot the measured coherence at integer orders.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of ``systematic_coherence``.
    out_dir : Path
        Directory for the PDF.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    styles = {
        "Cycle": ("#125582", "o", 5, "Canonical cycle"),
        "Phase": ("#c45616", "x", 4, "Phase-optimised cycle"),
        "Paley": ("#00796a", "s", 6, "Paley"),
        "Walsh": ("#73368a", "+", 8, "Walsh–Hadamard"),
    }
    for basis, (colour, marker, size, label) in styles.items():
        g = df[df["basis"] == basis].sort_values("n")
        if g.empty:
            continue
        ax.plot(
            g["n"], g["M_empirical"], marker, ms=size, color=colour, mfc="none", mew=1, label=label
        )
    ax.set_xlabel(r"Order $n$")
    ax.set_ylabel(r"Coherence $M(Q)$")
    ax.set_ylim(0.9, 2.1)
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=9, ncol=2, loc="center right", frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp1_coherence.pdf")
    plt.close(fig)


def plot_success_rates(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot estimated rates and pointwise Wilson intervals by order.

    Parameters
    ----------
    df : pandas.DataFrame
        Output of ``success_rate_grid``.
    out_dir : Path
        Directory for the combined PDF.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    orders = sorted(df["n"].unique())
    cols = min(2, len(orders))
    rows = (len(orders) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 2.66 * rows), squeeze=False)
    styles = (
        ("Cycle", "#125582", "o", "Canonical cycle", delta_cycle),
        ("Phase", "#c45616", "x", "Phase-optimised cycle", delta_phase),
    )
    for ax, n in zip(axes.flat, orders):
        block = df.loc[df["n"] == n]
        for basis, colour, marker, label, threshold in styles:
            g = block.loc[block["basis"] == basis].sort_values("trace_sum")
            if g.empty:
                continue
            x = g["trace_sum"].to_numpy()
            ax.fill_between(
                x,
                g["ci_lower"].to_numpy(),
                g["ci_upper"].to_numpy(),
                color=colour,
                lw=0,
                alpha=0.15,
            )
            ax.plot(
                x,
                g["rate"],
                marker=marker,
                markersize=3.0,
                markerfacecolor="none",
                color=colour,
                label=label,
                linewidth=1.0,
            )
            ax.axvline(threshold(int(n)), linewidth=1.2, linestyle="--", color=colour)
        ax.set_title(rf"$n={n}$", fontsize=11, pad=4)
        ax.tick_params(labelsize=9)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(True, alpha=0.2)
    for ax in axes.flat[len(orders) :]:
        ax.remove()
    handles = [
        Line2D([0], [0], color=colour, marker=marker, ms=4, mfc="none", label=label)
        for _, colour, marker, label, _ in styles
    ]
    handles.append(Line2D([0], [0], color="#535861", ls="--", label="Trace thresholds"))
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False, fontsize=9)
    fig.supxlabel(r"Trace $T$", fontsize=10, y=0.015)
    fig.supylabel("Observed success rate", fontsize=10, x=0.015)
    fig.tight_layout(rect=(0.03, 0.045, 1, 0.945), pad=0.75)
    fig.savefig(out_dir / "fig_exp2_success.pdf")
    plt.close(fig)


def plot_sharpness(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot the sharpness curve with the theoretical crossing."""
    fig, ax = plt.subplots(figsize=(4.8, 3.1))
    ax.plot(df["t"], df["min_entry"], color="#125582", linewidth=1.6)
    ax.axhline(0.0, color="0.45", linestyle="--", linewidth=1.0, alpha=0.7, label="Zero line")
    t_star = float(df["t_star"].iloc[0])
    ax.axvline(
        t_star, color="#c45616", linestyle="--", linewidth=1.0, alpha=0.7, label=rf"$t^*={t_star:.4f}$"
    )
    ax.set_xlabel(r"Prescribed eigenvalue $t$")
    ax.set_ylabel(r"$\min_{k,\ell} P(\Lambda)_{k\ell}$")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp3_sharpness.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_timing(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot construction and evaluation timings with asymptotic guides."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.1))
    for basis, marker, colour, size in [
        ("Cycle", "o", "#125582", 8),
        ("Phase", "x", "#c45616", 6),
        ("Walsh", "+", "#00796a", 5),
    ]:
        g = df[df["basis"] == basis].sort_values("n")
        if g.empty:
            continue
        for ax, column in [(ax1, "construction_time_ms"), (ax2, "evaluation_time_ms")]:
            ax.loglog(
                g["n"],
                g[column],
                marker=marker,
                ms=size,
                mfc="none",
                label=basis,
                color=colour,
                lw=1.2,
            )
    cycle = df[df["basis"] == "Cycle"].sort_values("n")
    anchor = cycle.iloc[-1]
    ref_n = cycle["n"].to_numpy(dtype=float)[-4:]
    ratio = ref_n / anchor["n"]
    ax1.loglog(
        ref_n,
        2.5 * anchor["construction_time_ms"] * ratio**2,
        ":",
        color="0.35",
        label=r"$\propto n^2$",
    )
    ax2.loglog(
        ref_n,
        2.5 * anchor["evaluation_time_ms"] * ratio**3,
        ":",
        color="0.35",
        label=r"$\propto n^3$",
    )
    ax1.set_xlabel(r"Dimension $n$")
    ax1.set_ylabel("Construction time (ms)")
    ax1.set_title("Generating $Q$")
    ax1.grid(True, alpha=0.3, which="both")
    ax1.legend(fontsize=8, frameon=False)
    ax2.set_xlabel(r"Dimension $n$")
    ax2.set_ylabel("Evaluation time (ms)")
    ax2.set_title(r"Forming $Q\Lambda Q^\top$")
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp4_timing.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot convergence of the success-rate estimate."""
    fig, ax = plt.subplots(figsize=(7, 5))
    g = df.sort_values("n_trials").reset_index(drop=True)
    lower = (g["rate"] - g["ci_lower"]).clip(lower=0.0).to_numpy()
    upper = (g["ci_upper"] - g["rate"]).clip(lower=0.0).to_numpy()
    yerr = np.vstack([lower, upper])
    ax.errorbar(
        g["n_trials"],
        g["rate"],
        yerr=yerr,
        fmt="o-",
        capsize=5,
        capthick=2,
        linewidth=2,
        markersize=8,
    )
    final = float(g.iloc[-1]["rate"])
    ax.axhline(final, color="0.45", linestyle="--", alpha=0.5, label=rf"Final estimate: {final:.4f}")
    ax.set_xlabel("Number of Monte-Carlo trials")
    ax.set_ylabel(r"Success rate $\mathbb{P}[P(\Lambda)\geq 0]$")
    ax.set_title("Convergence of Monte-Carlo estimate (95% CI)")
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fig_exp5_convergence.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_landscape(df: pd.DataFrame, out_dir: Path) -> None:
    """Plot the canonical and phase-optimised thresholds up to n=100."""
    n = df["n"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.45), sharex=True, height_ratios=(1, 1.4))
    upper, lower = axes
    upper.plot(n, df["delta_canonical"], "o", ms=5, mfc="none", color="#125582", label="Canonical")
    upper.plot(n, df["delta_phase"], "x", ms=4, color="#c45616", label="Phase-optimised")
    upper.set_ylabel("Trace threshold")
    upper.legend(frameon=False, loc="center right", ncol=2, fontsize=9)
    upper.set_ylim(-0.02, 0.55)
    gain = 0.5 - df["delta_phase"].to_numpy()
    for mask, label, colour, marker in [
        (n % 4 == 0, r"$4\mid n$", "#125582", "o"),
        (n % 4 == 2, r"$n\equiv 2\ (\mathrm{mod}\ 4)$", "#00796a", "s"),
        (n % 2 == 1, r"$n$ odd", "#c45616", "^"),
    ]:
        lower.loglog(n[mask], gain[mask], marker=marker, mfc="white", ms=4,
                     linewidth=0.8, color=colour, label=label)
    ticks = [3, 5, 10, 20, 40, 60, 100]
    lower.set_xticks(ticks, labels=[str(k) for k in ticks])
    lower.set_ylabel(r"$1/2-\delta_n^{(\mathrm{ph})}$")
    lower.set_xlabel(r"Order $n$")
    lower.legend(frameon=False, fontsize=9, loc="lower left")
    for ax in axes:
        ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_supp_threshold_landscape.pdf", bbox_inches="tight")
    plt.close(fig)
