"""Plot the R20 accuracy tables and representative TTC force sweeps."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from r20_benchmark import ROOT, load_record, SPECS
import r20_geometry as rg

FAMILY_TITLES = ("Lateral", "Longitudinal", "Combined Fx (Gx)", "Combined Fy (Gy)")
COLORS = {"shipped_nlls": "#718096", "checkpoint": "#b65522", "direct_nlls": "#166d67",
          "pooled": "#718096", "rbf_force": "#527db4", "rbf_distilled": "#166d67",
          "pooled_prior": "#527db4", "rbf_distilled_prior": "#166d67"}
LABELS = {"shipped_nlls": "Shipped NLLS", "checkpoint": "Archived PINN",
          "direct_nlls": "Direct NLLS", "pooled": "Fold-trained pooled NLLS",
          "rbf_force": "Force-only RBF PINN", "rbf_distilled": "NLLS-distilled RBF PINN",
          "pooled_prior": "Pooled NLLS with prior", "rbf_distilled_prior": "Distilled PINN with prior"}


def format_axis(ax, label):
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)


def spec_label(sid):
    _, size, _, width = sid.split("_")
    first, second = size.split("X")
    return f"{int(first) / 10:g}×{int(second) / 10:g}\n{int(width) / 10:g} in rim"


def plot_scores(out, rows, title, subtitle, methods, filename):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    fig.suptitle(title, fontsize=17, fontweight="bold")
    for ax, family, name in zip(axes.flat, rg.FAMILIES, FAMILY_TITLES):
        data = {(r["spec_id"], r["method"]): float(r["rmse_n"])
                for r in rows if r["family"] == family}
        specs = sorted({sid for sid, _ in data})
        positions = np.arange(len(specs))
        bar_width = .78 / len(methods)
        for i, method in enumerate(methods):
            ax.bar(positions + (i - (len(methods) - 1) / 2) * bar_width,
                   [data.get((sid, method), np.nan) for sid in specs], width=bar_width,
                   color=COLORS[method], label=LABELS[method])
        ax.set_title(name, loc="left", fontsize=12)
        ax.set_xticks(positions, [spec_label(sid) for sid in specs], fontsize=8)
        format_axis(ax, "Force RMSE (N)")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in methods],
               labels=[LABELS[m] for m in methods], loc="outside lower center", ncols=3, frameon=False,
               title=subtitle)
    fig.savefig(out / filename, dpi=170)
    plt.close(fig)


def plot_sweeps(out, data_dir):
    tag = "205X70_R20_70"
    model = rg.R20GeometryModel(out / "regularized_model.npz")
    with np.load(out / "nlls_controls.npz") as vectors:
        controls = dict(vectors)
    with np.load(ROOT / "pinn" / "pinn_weights.npz") as weights:
        archive = dict(weights)
    colors = {**COLORS, "rbf_distilled": "#527db4"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
    fig.suptitle("Representative 20.5×7.0 R20 force sweeps on a 7 in rim",
                 fontsize=16, fontweight="bold")
    for ax, prefix, name in zip(axes.flat, ("lat", "long", "GX", "GY"), FAMILY_TITLES):
        record = load_record(f"{prefix}_{tag}", data_dir)
        fz, alpha, camber, slip = record.conditions
        selected = min(np.unique(record.segments), key=lambda seg: sweep_distance(
            record.segments == seg, fz, alpha, camber, slip, prefix))
        idx = np.flatnonzero(record.segments == selected)
        degrees = np.rad2deg(np.arctan(alpha))
        lateral = prefix == "lat"
        x = degrees if lateral else slip
        bins = np.digitize(x[idx], np.linspace(x[idx].min(), x[idx].max(), 65)[1:-1])
        groups = [idx[bins == b] for b in np.unique(bins)]
        x_median = [np.median(x[group]) for group in groups]
        pure = record
        if record.family in rg.CARRIER:
            v = controls[SPECS[record.sid].depends_on]
            pure = record.with_carrier(v[:-2], v[-1])
        arch = (rg.checkpoint_params(archive, record.family, record.geometry)
                if not lateral else None)
        pred = {"shipped_nlls": record.predict(record.baseline),
                "direct_nlls": pure.predict(controls[record.sid][:len(record.baseline)]),
                "rbf_distilled": model.predict(record.family, record.geometry, fz,
                                               slip_angle_deg=degrees,
                                               camber_deg=np.rad2deg(np.arcsin(camber)),
                                               slip_ratio=slip)}
        if arch is not None:
            pred["checkpoint"] = record.predict(arch)
        ax.scatter(x[idx], record.measured[idx], s=5, color="#243042", alpha=.22, linewidths=0)
        for method, y in pred.items():
            ax.plot(x_median, [np.median(y[group]) for group in groups],
                    color=colors[method], linewidth=1.55, alpha=.9)
        ax.set_title(f"{name} · median load {np.median(fz[idx]):.0f} N", loc="left", fontsize=11)
        ax.set_xlabel("Slip angle (deg)" if lateral else "Slip ratio")
        format_axis(ax, "Force (N)")
    methods = ("shipped_nlls", "direct_nlls", "checkpoint", "rbf_distilled")
    handles = [plt.Line2D([], [], marker=".", linestyle="none", color="#243042", label="TTC data")]
    handles += [plt.Line2D([], [], color=colors[m], label=LABELS[m]) for m in methods]
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False,
               title="Fit-set examples · model lines show medians in slip bins")
    fig.savefig(out / "force_sweeps.png", dpi=170)
    plt.close(fig)


def plot_16_inch_predictions(out):
    model = rg.R20GeometryModel(out / "regularized_model.npz")
    slip = np.linspace(-.2, .2, 241)
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.3), layout="constrained")
    fig.suptitle("16.0×7.5–10 R20 predictions at 900 N", fontsize=16, fontweight="bold")
    for ax, family, title in zip(axes, rg.FAMILIES[1:], FAMILY_TITLES[1:]):
        slip_angle = 0.0 if family == "longitudinal" else -4.0
        for width, color in ((70, "#166d67"), (80, "#b65522")):
            geometry = rg.geometry_for_tag(f"160X75_R20_{width}")
            force = model.predict(family, geometry, 900, slip_angle_deg=slip_angle,
                                  camber_deg=1.0, slip_ratio=slip)
            ax.plot(slip, force, color=color, linewidth=2, label=f"{width / 10:g} in rim")
        pooled = model.predict(family, geometry, 900, slip_angle_deg=slip_angle,
                               camber_deg=1.0, slip_ratio=slip, pooled=True)
        ax.plot(slip, pooled, color="#718096", linestyle="--", linewidth=1.5, label="Pooled with prior")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel("Slip ratio")
        format_axis(ax, "Force (N)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
               title="Unmeasured straight-line and combined-slip cases · 1° camber, −4° combined slip angle")
    fig.savefig(out / "16_inch_predictions.png", dpi=170)
    plt.close(fig)


def sweep_distance(mask, fz, alpha, camber, slip, prefix):
    target_alpha = 0.0 if prefix in ("lat", "long") else 0.075
    excursion = np.ptp(alpha[mask] if prefix == "lat" else slip[mask])
    return (abs(np.median(fz[mask]) - 850) / 350 + abs(np.median(camber[mask])) / .06
            + abs(abs(np.median(alpha[mask])) - target_alpha) / .08
            + .03 / max(excursion, .001))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis" / "r20")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    with (args.out / "accuracy.csv").open() as file:
        rows = list(csv.DictReader(file))
    matched = [r for r in rows if r["protocol"] == "archive"]
    matched += [r for r in rows if r["protocol"] == "refit" and r["method"] == "direct_nlls"
                and r["family"] not in rg.CARRIER]
    with (args.out / "archive_polish.csv").open() as file:
        matched += [dict(r, method="direct_nlls") for r in csv.DictReader(file)]
    with (args.out / "regularized_accuracy.csv").open() as file:
        rows.extend(csv.DictReader(file))
    plot_scores(args.out, matched, "Measured force benchmark",
                "Full fit sets · all Gx and Gy bars use the same shipped pure-slip inputs",
                ("shipped_nlls", "checkpoint", "direct_nlls"), "measured_benchmark.png")
    plot_scores(args.out, [r for r in rows if r["protocol"] == "holdout_size"],
                "Geometry transfer to a tire size omitted from training",
                "Both rim widths omitted together · combined inputs also predicted",
                ("pooled", "pooled_prior", "rbf_distilled_prior"), "size_holdout.png")
    plot_scores(args.out, [r for r in rows if r["protocol"] == "holdout_configuration"],
                "Geometry transfer to a rim configuration omitted from training",
                "Another rim width of the same tire size stays in the training fold",
                ("pooled", "rbf_distilled", "rbf_distilled_prior"), "configuration_holdout.png")
    plot_sweeps(args.out, args.data_dir)
    plot_16_inch_predictions(args.out)
