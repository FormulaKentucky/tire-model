"""Package the current tire model, reference calibrations, and selected figures.

Run from code/ after a fit or from a clean checkout.
"""
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import fit_pipeline as fp

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
OUT = os.path.join("outputs", "for_william")
MZ_ORDER = ("D_t", "C_t", "B_t", "E_t", "D_r", "C_r", "B_r", "S_arm", "S_ht")

CODE = ("magic.py", "fit_pipeline.py", "run_baseline.py", "run_spec_worker.py",
        "progress.py", "audit_literals.py", "verify_mx.py", "export_params.py",
        "export_bundle.py", "tire_predict.py", "USAGE.md", "DECISIONS.md", "verify_mz.py",
        "r20_runtime.py", "r20_geometry.py", "r20_hierarchical.py", "r20_force_weights.npz",
        "r20_moments.py", "r20_moment_weights.npz",
        "requirements.txt")
ANALYSIS = ("mx_probe.py", "mx_variance.py", "mx_pressure.py",
            "mx_holdout.py", "mz_identifiability.py", "mz_first_pass.py")
REPORT_ASSETS = (
    "MODEL_STATUS.md",
    "force/baseline/measured_benchmark.png",
    "force/baseline/force_sweeps.png",
    "force/baseline/16_inch_predictions.png",
    "force/hierarchy/geometry_holdouts.png",
    "force/tuning/huber_cutoff_sweep.png",
    "pressure/shared_parameters/holdout_sweep.csv",
    "pressure/analytical_residual/pressure_residual_transfer.png",
    "moments/REPORT.md",
    "moments/moment_accuracy.csv",
    "moments/moment_folds.csv",
    "moments/moment_accuracy.png",
    "moments/solver_diagnostics.json",
)


def fresh(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)


def copy_code():
    fresh(os.path.join(OUT, "code"))
    os.makedirs(os.path.join(OUT, "code", "analysis"), exist_ok=True)
    got = []
    for name in CODE:
        src = CODE_DIR / name
        if src.is_file():
            shutil.copy2(src, os.path.join(OUT, "code", name))
            got.append(name)
    for name in ANALYSIS:
        src = CODE_DIR / "analysis" / name
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(OUT, "code", "analysis", name))
            got.append("analysis/" + name)
    return got


def high_level():
    """Second-pass vectors: the four force families plus MX."""
    d = os.path.join(OUT, "high_level_params")
    fresh(d)
    src = Path("outputs/baseline_params.parquet")
    if not src.is_file():
        shutil.copytree(ROOT / "high_level_params", d, dirs_exist_ok=True)
        table = pd.read_csv(Path(d) / "all_params_long.csv")
        return table.spec_id.nunique(), len(list((Path(d) / "npy").glob("*.npy")))

    df = pd.read_parquet(src)
    df.to_csv(os.path.join(d, "all_params_long.csv"), index=False)

    wide = (df.pivot_table(index=["spec_id", "family"], columns="param_name",
                           values="value").reset_index())
    wide.to_csv(os.path.join(d, "all_params_wide.csv"), index=False)

    # Raw vectors in magic.py's own order, ready to pass to tm_lat/tm_long/GX/GY.
    nd = os.path.join(d, "npy")
    os.makedirs(nd, exist_ok=True)
    n = 0
    for sid in fp.ALL_SPECS:
        src = os.path.join("outputs", "specs", sid + ".npy")
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(nd, sid + ".npy"))
            n += 1

    for extra in ("baseline_diagnostics.parquet",
                  "baseline_param_uncertainty.parquet"):
        p = os.path.join("outputs", extra)
        if os.path.exists(p):
            pd.read_parquet(p).to_csv(
                os.path.join(d, extra.replace(".parquet", ".csv")), index=False)
    return df.spec_id.nunique(), n


def low_level():
    """MZ per-segment first-pass coefficients, shaped for second_pass_MZ."""
    d = os.path.join(OUT, "low_level_params_MZ")
    fresh(d)
    src = os.path.join("outputs", "mz_first_pass.parquet")
    if not os.path.exists(src):
        shutil.copytree(ROOT / "low_level_params_MZ", d, dirs_exist_ok=True)
        shapes = {p.stem.removeprefix("BCDE_params_"): np.load(p, allow_pickle=False).shape
                  for p in Path(d).glob("BCDE_params_*.npy")}
        return shapes, sum(n_segments for _, n_segments in shapes.values())
    mz = pd.read_parquet(src).sort_values(["tire", "segment"])
    mz.to_csv(os.path.join(d, "mz_first_pass_all_segments.csv"), index=False)

    shapes = {}
    for tire, g in mz.groupby("tire"):
        g = g.sort_values("segment")
        # (9, n_seg): row j is parameter j across segments. See module docstring.
        M = np.vstack([g[p].to_numpy(dtype=float) for p in MZ_ORDER])
        np.save(os.path.join(d, "BCDE_params_%s.npy" % tire), M)
        g[["segment"] + list(MZ_ORDER)].to_csv(
            os.path.join(d, "BCDE_params_%s.csv" % tire), index=False)
        shapes[tire] = M.shape
    return shapes, len(mz)


def copy_report():
    destination = Path(OUT) / "analysis"
    fresh(destination)
    for relative in REPORT_ASSETS:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "analysis" / relative, target)


README = """# R20 tire model

Start with [the usage guide](code/USAGE.md). The NumPy runtime and selected
force weights are in the code directory. The separate parameter directories
contain the NLLS reference calibration and first-pass MZ arrays.

For an unmeasured R20 geometry, use the hierarchical force model and compare
against the regularized pooled NLLS control. Measured setups can use the
direct force-space NLLS weights where measurements exist.
See the [current model report](analysis/MODEL_STATUS.md) for benchmarks.
"""


def main():
    os.makedirs(OUT, exist_ok=True)
    code = copy_code()
    n_specs, n_npy = high_level()
    shapes, n_seg = low_level()
    copy_report()

    with open(os.path.join(OUT, "README.md"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write(README)

    zpath = os.path.join("outputs", "tire_params_for_william.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT):
            for f in files:
                full = os.path.join(root, f)
                z.write(full, os.path.relpath(full, OUT))

    print("bundle: %s" % OUT)
    print("  code            %d files" % len(code))
    print("  high level      %d specs, %d npy vectors" % (n_specs, n_npy))
    print("  low level (MZ)  %d segments" % n_seg)
    for t in sorted(shapes):
        print("      %-16s BCDE_params shape %s" % (t, shapes[t]))
    print("  report assets   %d" % len(REPORT_ASSETS))
    print("\nzip: %s  (%.1f MB)" % (zpath, os.path.getsize(zpath) / 1e6))


if __name__ == "__main__":
    main()
