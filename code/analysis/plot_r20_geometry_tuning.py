"""Plot the geometry and Huber sweep plus the nested validation scores."""
import argparse
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tune_r20_geometry import CUTOFFS, MODES, ROOT, label, load_grid, load_rows, summarize

RUNS = (
    ("holdout_size", "Whole tire size omitted"),
    ("holdout_configuration", "One rim configuration omitted"),
)
COLORS = ("#758294", "#b95a2e", "#527db4", "#16746b")
MODE_LABELS = ("Fixed geometry weights", "Learned distance weights",
               "Geometry-conditioned sweep", "Both geometry changes")


def style(ax):
    ax.grid(axis="y", alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def cutoffs(out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    fig.suptitle("R20 force accuracy across Huber cutoffs", fontsize=16, fontweight="bold")
    for ax, (protocol, name) in zip(axes, RUNS):
        scores = summarize(load_grid(out, protocol))
        x = np.arange(len(CUTOFFS))
        for mode, desc, color in zip(MODES, MODE_LABELS, COLORS):
            y = [scores[label(mode, delta)] for delta in CUTOFFS]
            ax.plot(x, y, marker="o", markersize=4, linewidth=1.7, color=color, label=desc)
        ax.set_xticks(x, [f"{100 * c:g}" if c is not None else "L2" for c in CUTOFFS])
        ax.axvline(CUTOFFS.index(.045), color="#718096", alpha=.26, linestyle="--")
        ax.set_xlabel("Huber cutoff (% of configuration p95 absolute force)")
        ax.set_ylabel("Mean normalized force RMSE (%)")
        ax.set_title(name, loc="left", fontsize=12)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(out / "huber_cutoff_sweep.png", dpi=170)
    plt.close(fig)


def nested(out):
    rows = load_rows(out / "nested_holdout_size.csv")
    methods = ("existing_4.5pct", "tune_cutoff_only", "tune_all")
    names = ("Current hierarchy, 4.5%", "Tune cutoff only", "Tune cutoff and geometry")
    families = ("lateral", "longitudinal", "gx", "gy")
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    fig.suptitle("Nested validation on unseen R20 tire sizes", fontsize=15, fontweight="bold")
    x = np.arange(len(families))
    for i, (method, name, color) in enumerate(zip(methods, names, (COLORS[0], COLORS[2], COLORS[3]))):
        score = [mean(float(r["rmse_n"]) for r in rows if r["method"] == method and r["family"] == family)
                 for family in families]
        ax.bar(x + (i - 1) * .245, score, width=.23, color=color, label=name)
    ax.set_xticks(x, ("Lateral", "Longitudinal", "Combined Fx", "Combined Fy"))
    ax.set_ylabel("Mean force RMSE (N)")
    style(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(out / "nested_size_validation.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/r20_geometry_tuning")
    args = parser.parse_args()
    cutoffs(args.out)
    nested(args.out)
