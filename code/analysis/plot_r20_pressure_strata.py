"""Plot R20 pressure-stratified NLLS errors on omitted sweeps."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from r20_pressure_strata import ROOT, BANDS_PSI


def plot(out):
    with (out / "nlls_accuracy.csv").open(newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["protocol"] == "holdout_sweep"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.3), layout="constrained")
    fig.suptitle("Pressure-specific NLLS on held-out sweeps", fontsize=16, fontweight="bold")
    methods = (("nlls_blind", "One fit across pressures", "#788599"),
               ("nlls_by_band", "Separate fits by pressure band", "#17766d"),
               ("nlls_linear_pressure", "Continuous pressure correction", "#ac5a35"))
    x = np.arange(len(BANDS_PSI))
    for ax, family, title in zip(axes.flat, ("lateral", "longitudinal", "gx", "gy"),
                                ("Lateral", "Longitudinal", "Combined Fx", "Combined Fy")):
        for i, (method, label, color) in enumerate(methods):
            values = [mean(float(r["rmse_n"]) for r in rows if r["family"] == family
                           and r["method"] == method and int(r["pressure_psi"]) == band)
                      for band in BANDS_PSI]
            ax.bar(x + (i-1)*.25, values, width=.23, color=color, label=label)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_ylabel("Mean force RMSE (N)")
        ax.set_xticks(x, BANDS_PSI)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Nominal pressure band (psi)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(out / "nlls_pressure_band_errors.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/r20_pressure_strata")
    plot(parser.parse_args().out)
