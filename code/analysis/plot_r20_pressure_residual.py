"""Plot analytical pressure corrections and their held-out performance."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from r20_pressure_residual import ROOT, SPECS, load_calibration, predict_conditions, write_csv
import r20_geometry as rg
import r20_hierarchical as rh


def curve_rows(out):
    model = load_calibration(out / "measured_residual_models.npz")
    pressure = np.unique(np.r_[np.linspace(55, 96, 83), rh.PRESSURE_NOMINAL_KPA])
    rows = []
    for sid, spec in SPECS.items():
        family = spec.family
        geometry = rg.geometry_for_tag(sid.split("_", 1)[1])
        kwargs = dict(pressure_kpa=pressure, slip_angle_deg=-4.0, slip_ratio=.08, specimen_id=sid)
        base = predict_conditions(model, family, geometry, 900, method="baseline", **kwargs)
        for method in ("linear", "specimen_quadratic"):
            response = predict_conditions(model, family, geometry, 900, method=method, **kwargs) - base
            rows.extend({"spec_id": sid, "family": family, "method": method,
                         "pressure_kpa": p, "correction_n": delta} for p, delta in zip(pressure, response))
    write_csv(out / "measured_pressure_curves.csv", rows)
    return rows


def plot_curves(out, rows):
    methods = {"linear": ("Shared linear law", "#3977a5"),
               "specimen_quadratic": ("Specimen-weighted quadratic law", "#167560")}
    families = ("lateral", "longitudinal", "gx", "gy")
    titles = ("Lateral", "Longitudinal", "Combined Fx", "Combined Fy")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), layout="constrained")
    fig.suptitle("Analytical force correction versus inflation pressure", fontsize=16, fontweight="bold")
    for ax, family, title in zip(axes.flat, families, titles):
        specs = sorted({r["spec_id"] for r in rows if r["family"] == family})
        for method, (label, color) in methods.items():
            for i, sid in enumerate(specs):
                subset = [r for r in rows if r["spec_id"] == sid and r["method"] == method]
                ax.plot([r["pressure_kpa"] for r in subset], [r["correction_n"] for r in subset],
                        color=color, alpha=.56, linewidth=1.45, label=label if i == 0 else None)
        ax.axhline(0, color="#727d8e", linewidth=.7)
        ax.axvline(rh.PRESSURE_NOMINAL_KPA, color="#727d8e", linewidth=.8, linestyle="--")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Pressure (kPa)")
        ax.set_ylabel("Signed correction (N)")
        ax.grid(axis="y", alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False,
               title="One curve per measured specimen · 900 N, 0° camber, −4° slip angle, slip ratio 0.08")
    fig.savefig(out / "analytical_pressure_curves.png", dpi=170)
    plt.close(fig)


def plot_transfer(out):
    protocols = (("holdout_sweep", "New sweep"), ("holdout_pressure", "Omitted pressure"),
                 ("holdout_configuration_geometry", "New rim"),
                 ("holdout_size_geometry", "New size"),
                 ("holdout_size_pressure_geometry", "New size & pressure"))
    methods = (("baseline", "Frozen baseline", "#8190a2"),
               ("pressure_only", "Pressure-only polynomial", "#bd7950"),
               ("linear", "Linear operating correction", "#3977a5"),
               ("geometry_quadratic", "Geometry-weighted quadratic", "#167560"))
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    fig.suptitle("Pressure residual corrections on matched held-out data", fontsize=16, fontweight="bold")
    for i, (protocol, label) in enumerate(protocols):
        with (out / f"{protocol}.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        for j, (method, desc, color) in enumerate(methods):
            v = [mean(float(r["nrmse_pct"]) for r in rows
                      if r["method"] == method and r["family"] == family) for family in rg.FAMILIES]
            ax.bar(i + (j-1.5)*.205, mean(v), width=.19, label=desc if i == 0 else None, color=color)
    ax.set_xticks(range(len(protocols)), [label for _, label in protocols])
    ax.set_ylabel("Mean normalized force RMSE (%)")
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(out / "pressure_residual_transfer.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/pressure/analytical_residual")
    args = parser.parse_args()
    plot_curves(args.out, curve_rows(args.out))
    plot_transfer(args.out)
