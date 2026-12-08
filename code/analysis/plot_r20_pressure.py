"""Plot matched R20 holdouts and the learned lateral pressure response."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from r20_pressure import ROOT
import r20_geometry as rg
import r20_hierarchical as rh


def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def style(ax):
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def holdouts(out):
    runs = (("holdout_size", "Whole tire size omitted"), ("holdout_configuration", "New rim configuration"),
            ("holdout_pressure", "Pressure band omitted"))
    methods = (("pressure_blind", "Pressure blind", "#758396"),
               ("pressure_fixed_weight", "Pressure input, fixed weight", "#b15e33"),
               ("pressure_learned_weight", "Learned pressure weight", "#236e64"),
               ("pressure_compact", "Compact pressure response", "#537cb2"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    fig.suptitle("Force error with and without inflation pressure", fontsize=16, fontweight="bold")
    for ax, (protocol, title) in zip(axes, runs):
        rows = read(out / f"{protocol}.csv")
        xpos = np.arange(len(rg.FAMILIES))
        for i, (method, label, color) in enumerate(methods):
            error = [mean(float(r["rmse_n"]) for r in rows if r["method"] == method and r["family"] == family)
                     for family in rg.FAMILIES]
            ax.bar(xpos + (i - 1.5) * .18, error, width=.17, color=color, label=label)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks(xpos, ("Lateral", "Longitudinal", "Combined Fx", "Combined Fy"), fontsize=9)
        ax.set_ylabel("Mean force RMSE (N)")
        ax.set_ylim(0, 290)
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(out / "pressure_holdouts.png", dpi=170)
    plt.close(fig)


def lateral_response(out, model_name):
    model = rh.R20HierarchicalModel(out / f"{model_name}.npz")
    geometry = rg.geometry_for_tag("205X70_R20_70")
    angle = np.linspace(-12, 12, 251)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    fig.suptitle("Predicted lateral force at four inflation pressures", fontsize=16, fontweight="bold")
    for load, ax in zip((600, 1200), axes):
        for pressure, color in zip((55, 69, 82.7, 96), ("#664a89", "#537cb2", "#236e64", "#b15e33")):
            ax.plot(angle, model.predict("lateral", geometry, load, slip_angle_deg=angle,
                                        pressure_kpa=pressure),
                    color=color, linewidth=1.8, label=f"{pressure:g} kPa")
        ax.set_title(f"{load} N vertical load", loc="left", fontsize=11)
        ax.set_xlabel("Slip angle (deg)")
        ax.set_ylabel("Lateral force (N)")
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False,
               title="20.5×7.0–13 R20 on a 7 in rim, zero camber")
    fig.savefig(out / "lateral_pressure_response.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/r20_pressure")
    parser.add_argument("--model", default="pressure_learned_weight")
    args = parser.parse_args()
    holdouts(args.out)
    lateral_response(args.out, args.model)
