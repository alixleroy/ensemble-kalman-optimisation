"""Shared helpers: rate fit, parallel map, result caching, plotting."""
import os
import sys
import multiprocessing as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PLOT_ONLY = "--plot-only" in sys.argv[1:]

COLORS = ["#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
          "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#1f77b4"]
MARKERS = ['o', 's', 'D', '^', 'v', 'P', 'X']
LINESTYLES = ['-', '--', '-.', ':']

PAPER_RC = {"font.size": 14, "axes.labelsize": 18, "axes.titlesize": 18, "legend.fontsize": 14,
            "xtick.labelsize": 14, "ytick.labelsize": 14, "lines.linewidth": 2.5}


def out_dir(name):
    path = os.path.join(ROOT, "figures", name)
    os.makedirs(path, exist_ok=True)
    return path


def save(fig, folder, fname):
    fig.savefig(os.path.join(folder, fname), format="pdf", bbox_inches="tight")
    plt.close(fig)
    print("saved", os.path.join(folder, fname))


def cached(path, compute):
    """Run compute() and save its dict of arrays to path, or load it with --plot-only."""
    if PLOT_ONLY:
        return dict(np.load(path))
    res = compute()
    np.savez(path, **res)
    return res


def pmap(func, tasks):
    """Parallel map over independent tasks (fork pool), results in task order."""
    n_workers = int(os.environ.get("EKO_WORKERS", max(os.cpu_count() - 2, 1)))
    with mp.get_context("fork").Pool(n_workers) as pool:
        return pool.map(func, tasks, chunksize=1)


def fit_rate(y, y_start=1e-3, floor=1e-11, min_points=10):
    """Exponential decay rate of y on [first iterate < y_start, last iterate > floor]."""
    y = np.asarray(y, dtype=float)
    pos = np.isfinite(y) & (y > 0)
    if pos.sum() < 5:
        return np.nan, 0, len(y), np.nan
    below = np.nonzero(pos & (y < y_start))[0]
    start = below[0] if below.size else len(y) // 2
    above = np.nonzero(pos & (y > floor))[0]
    end = above[-1] + 1 if above.size else len(y)
    if end <= start:
        end = len(y)
    if end - start >= min_points:
        slope, intercept = np.polyfit(np.arange(start, end), np.log(y[start:end]), 1)
        return -slope, start, end, intercept
    return np.nan, start, end, np.nan


def sci_label(x, lo=1):
    """LaTeX label, scientific notation outside [lo, 1000)."""
    if lo <= x < 1000:
        return f"{x:.3g}"
    mant, exp = f"{x:.2e}".split("e")
    return f"{float(mant):.3g}\\times10^{{{int(exp)}}}"


def band(ax, mean, std, label, color, ylabel, step=10, lw=2.5):
    """Mean +- std against the iteration index, log scale."""
    x = np.arange(1, len(mean) + 1, step)
    m, s = mean[::step], std[::step]
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.15)
    ax.semilogy(x, m, linewidth=lw, color=color, label=label)
    ax.set_xlabel("Iteration index", fontsize=18)
    ax.set_ylabel(ylabel, fontsize=18)
    if ylabel == "Effective rank":
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(axis="both", labelsize=14)
    ax.grid(True, which="both", linestyle="--", linewidth=0.6)


def legend_right(ax):
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0, fontsize=12, frameon=True)
