"""Plot held-out sweep RMSE by nominal pressure and tire-and-rim setup."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "analysis/pressure/shared_parameters"
PRESSURES = (8, 10, 12, 14)
FAMILIES = {
    "lateral": ("Lateral force", "lateral"),
    "longitudinal": ("Longitudinal force", "longitudinal"),
    "gx": ("Combined Fx", "combined_fx"),
    "gy": ("Combined Fy", "combined_fy"),
}
METHODS = {
    "shared_blind": ("Pressure blind", "#8290a2"),
    "frozen_latent_pressure": ("External correction, frozen coefficients", "#127a69"),
    "external_pressure": ("External correction, jointly fitted shared coefficients", "#4c64aa"),
}
RIM_DIAMETERS = {"160X75": 10, "180X60": 10, "205X70": 13}


def specimen_title(spec_id):
    _, size, _, rim_width = spec_id.split("_")
    diameter, width = (int(value) / 10 for value in size.split("X"))
    return f"{diameter:g} × {width:g}–{RIM_DIAMETERS[size]}  ·  {int(rim_width) / 10:g} in rim"


def plot_family(rows, family, out):
    title, suffix = FAMILIES[family]
    specimens = sorted({r["spec_id"] for r in rows})
    scores = {(r["spec_id"], int(r["pressure_psi"]), r["method"]): float(r["rmse_n"])
              for r in rows}
    sweeps = {(r["spec_id"], int(r["pressure_psi"])): int(r["n_segments"])
              for r in rows if r["method"] == "shared_blind"}
    expected = {(specimen, pressure, method) for specimen in specimens
                for pressure in PRESSURES for method in METHODS}
    if len(rows) != len(scores) or scores.keys() != expected or not np.isfinite(list(scores.values())).all():
        raise ValueError(f"incomplete, duplicated, or nonfinite scores for {family}")

    cols = len(specimens) // 2
    fig, axes = plt.subplots(2, cols, figsize=(5 * cols, 7.1), sharey=True, layout="constrained")
    fig.suptitle(f"R20 {title.lower()} error by nominal pressure", fontsize=18, fontweight="bold")
    xpos = np.arange(len(PRESSURES))
    bar_width = .24
    upper = 25 * np.ceil(max(scores.values()) * 1.15 / 25)
    for ax, specimen in zip(axes.flat, specimens):
        for i, (method, (label, color)) in enumerate(METHODS.items()):
            values = [scores[specimen, pressure, method] for pressure in PRESSURES]
            bars = ax.bar(xpos + (i - 1) * bar_width, values, bar_width * .91,
                          color=color, label=label)
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8, color="#253246")
        ax.set_title(specimen_title(specimen), loc="left", fontsize=12, fontweight="bold")
        ax.set_xticks(xpos, [f"{pressure} psi\n{sweeps[specimen, pressure]} sweeps"
                            for pressure in PRESSURES], fontsize=9)
        ax.set_ylim(0, upper)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Held-out sweep RMSE (N)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False,
               fontsize=10, title="Same test sweeps for all three models")
    fig.savefig(out / f"pressure_error_{suffix}.png", dpi=165)
    plt.close(fig)


def plot(out):
    with (out / "holdout_sweep.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for family in FAMILIES:
        plot_family([row for row in rows if row["family"] == family], family, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    plot(parser.parse_args().out)
