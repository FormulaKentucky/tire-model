"""Plot mean per-tire moment nRMSE from the benchmark CSV."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "direct_nlls_same_force": ("Direct least squares", "#59718a"),
    "direct_nlls_pressure": ("Direct NLLS + pressure", "#935d38"),
    "pooled_nlls": ("Pooled least squares", "#818c97"),
    "pacejka": ("Mx 4.122–124", "#765487"),
    "pacejka_camber": ("Mx 4.122–124 + camber", "#b18a3e"),
    "pinn": ("Moment head", "#16766c"),
}


def plot(directory):
    with (directory / "moment_accuracy.csv").open() as file:
        rows = list(csv.DictReader(file))
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.4), layout="constrained")
    fig.suptitle("R20 moment prediction on held-out measurements", fontsize=16)
    for row_axes, protocol, split in zip(
        axes, ("holdout_sweep", "holdout_size"), ("Held-out sweeps", "Held-out tire sizes")
    ):
        for ax, family, title in zip(row_axes, ("mx", "mz"), ("Overturning moment", "Aligning moment")):
            ax.set_title(f"{split} · {title}", loc="left", fontsize=11)
            selected = [row for row in rows if row["protocol"] == protocol and row["family"] == family]
            active = [method for method in METHODS if any(r["method"] == method for r in selected)]
            x = np.arange(2)
            width = .78 / len(active)
            for i, method in enumerate(active):
                label, color = METHODS[method]
                values = [mean(float(r["nrmse_pct"]) for r in selected
                               if r["method"] == method and r["regime"] == regime)
                          for regime in ("cornering", "straight")]
                bars = ax.bar(x + (i - (len(active) - 1) / 2) * width, values,
                              width=width * .9, label=label, color=color)
                ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
            ax.set_xticks(x, ("Cornering", "Straight-line sweeps"))
            ax.set_ylabel("Mean nRMSE (%)")
            ax.margins(y=.16)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
    handles = {}
    for ax in axes.flat:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles[label] = handle
    fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(directory / "moment_accuracy.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/moments")
    plot(parser.parse_args().out)
