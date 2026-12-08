"""Draw the held-out force scores and an operating-point coefficient comparison."""
import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from r20_hierarchical_benchmark import ROOT
import r20_geometry as rg
import r20_hierarchical as rh

METHODS = {
    "rbf_distilled_prior": ("Current RBF PINN", "#717d91"),
    "flat_huber": ("Tire level only + Huber", "#ba6b34"),
    "hier_l2": ("Joint hierarchy + L2", "#5079ad"),
    "hier_huber": ("Joint hierarchy + Huber", "#16786b"),
}


def axis_style(ax):
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def scores(out):
    with (ROOT / "analysis/force/baseline/regularized_accuracy.csv").open() as source:
        baseline = list(csv.DictReader(source))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), layout="constrained")
    fig.suptitle("R20 force error on unseen configurations", fontsize=16, fontweight="bold")
    protocols = (("holdout_size", "Whole tire size omitted"),
                 ("holdout_configuration", "One rim configuration omitted"))
    xpos = np.arange(len(rg.FAMILIES))
    for ax, (protocol, title) in zip(axes, protocols):
        with (out / f"{protocol}.csv").open() as source:
            rows = [r for r in baseline if r["protocol"] == protocol] + list(csv.DictReader(source))
        for j, (method, (label, color)) in enumerate(METHODS.items()):
            rmse = [mean(float(r["rmse_n"]) for r in rows
                         if r["method"] == method and r["family"] == family)
                    for family in rg.FAMILIES]
            ax.bar(xpos + (j - 1.5) * .18, rmse, width=.18, color=color, label=label)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xticks(xpos, ("Lateral", "Longitudinal", "Combined Fx", "Combined Fy"))
        ax.set_ylabel("Mean force RMSE (N)")
        ax.set_ylim(0, 282)
        axis_style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(out / "geometry_holdouts.png", dpi=170)
    plt.close(fig)


def coefficients(out):
    model = rh.R20HierarchicalModel(out / "hierarchical_model.npz")
    geometry = rg.geometry_for_tag("205X70_R20_70")
    load = np.linspace(250, 1750, 151)
    conditions = dict(slip_angle_deg=4, camber_deg=2)
    basic = model.coefficients("lateral", geometry, load, tire_only=True, **conditions)
    joint = model.coefficients("lateral", geometry, load, **conditions)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), layout="constrained")
    fig.suptitle("20.5×7.0–13 R20 lateral shape coefficients on a 7 in rim",
                 fontsize=15, fontweight="bold")
    titles = ("B · stiffness factor", "C · shape factor", "D · amplitude (N)",
              "E · curvature", "Sh · horizontal shift", "Sv · vertical shift (N)")
    for ax, term, label in zip(axes.flat, basic, titles):
        ax.plot(load, basic[term], color="#717d91", linewidth=2, label="Tire-level terms")
        ax.plot(load, joint[term], color="#16786b", linewidth=2, label="Joint Huber terms")
        ax.set_title(label, loc="left", fontsize=11)
        axis_style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Vertical load (N)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False,
               title="Model evaluation at 4° slip angle and 2° camber")
    fig.savefig(out / "coefficient_layers.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/force/hierarchy")
    args = parser.parse_args()
    scores(args.out)
    coefficients(args.out)
