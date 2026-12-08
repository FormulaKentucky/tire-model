"""Fit and benchmark pressure-dependent Pacejka coefficients for R20 tires."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from r20_benchmark import BANDS_PSI, GENERIC, SCALES, load_record, pressure_bands, solve_constant
from r20_hierarchical_benchmark import (ROOT, SPECS, HeadOptions, evaluate, fit_all,
                                       prepare_record, write_csv)
from tune_r20_geometry import configuration, grouped_splits, size
import fit_pipeline as fp
import r20_geometry as rg

METHODS = {
    "pressure_blind": HeadOptions(max_iter=90),
    "pressure_fixed_weight": HeadOptions(pressure=True, max_iter=90),
    "pressure_learned_weight": HeadOptions(pressure=True, learn_pressure_weight=True, max_iter=90),
    "pressure_geometry": HeadOptions(pressure=True, learn_pressure_weight=True,
                                     pressure_geometry=True, max_iter=90),
}
COMPACT = {
    "pressure_compact_fixed": HeadOptions(pressure=True, pressure_compact=True, max_iter=90),
    "pressure_compact": HeadOptions(pressure=True, learn_pressure_weight=True,
                                    pressure_compact=True, max_iter=90),
}


def fold_controls(records):
    """Fit pressure-blind first-pass carriers using only the outer training rows."""
    training = {}
    coefficients = {}
    for family in rg.FAMILIES:
        for record in (r for r in records if r.family == family):
            if family in rg.CARRIER:
                sid = SPECS[record.sid].depends_on
                record = record.with_carrier(coefficients[sid], training[sid].fz0)
            else:
                record = replace(record, fz0=float(np.mean(record.conditions[0])))
            training[record.sid] = record
            seed = np.array(GENERIC[family])
            scale = np.array(SCALES[family])
            rng = np.random.default_rng(139)
            seeds = [seed, *(seed + scale * rng.normal(0, .08, len(seed)) for _ in range(2))]
            vector, _ = solve_constant([record.sample(6000)], seeds, subsample=2200,
                                       polish=1, fit_limit=65, prior_strength=.012)
            coefficients[record.sid] = vector
    return training, coefficients




def pressure_holdout(records, group, methods):
    train, test = [], []
    for record in records:
        mask = pressure_bands(record) == group
        for keep, dest in ((~mask, train), (mask, test)):
            subset = record.subset(keep)
            if subset.measured.size:
                dest.append(replace(subset, scale=np.percentile(np.abs(subset.measured), 95)))
    training, controls = fold_controls(train)
    train_entries = [prepare_record(r, controls) for r in training.values()]
    test_entries = [prepare_record(replace(r, fz0=training[r.sid].fz0), controls) for r in test]
    return fit_split(str(group), train_entries, test_entries, controls, "holdout_pressure", methods)


def fit_split(name, train, test, controls, protocol, methods):
    models, diagnostics = fit_all(train, controls, methods)
    scores = evaluate(test, controls, models, protocol)
    rows = [dict(row, fold=name) for row in scores]
    print(f"{protocol} {name} complete", flush=True)
    return rows, diagnostics, models if protocol == "all_fit" else None


def coverage(records):
    rows = []
    for record in records:
        bands = pressure_bands(record)
        for psi in BANDS_PSI:
            mask = bands == psi
            pressure = record.pressure[mask]
            if pressure.size:
                rows.append({"spec_id": record.sid, "family": record.family,
                             "nominal_band_psi": psi, "n_rows": len(pressure),
                             "n_segments": len(np.unique(record.segments[mask])),
                             "min_kpa": float(np.min(pressure)), "max_kpa": float(np.max(pressure)),
                             "median_kpa": float(np.median(pressure))})
    return rows


def run(data, out, workers, protocol, compact_only):
    out.mkdir(parents=True, exist_ok=True)
    methods = COMPACT if compact_only else METHODS | COMPACT
    suffix = "_compact" if compact_only else ""
    with np.load(ROOT / "analysis/r20/nlls_controls.npz", allow_pickle=False) as saved:
        controls = {sid: saved[sid][:fp.N_FITTED[spec.family]] for sid, spec in SPECS.items()}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        records = list(pool.map(partial(load_record, data_dir=data, require_pressure=True), SPECS))
        if protocol == "holdout_pressure":
            jobs = [pool.submit(pressure_holdout, records, psi, methods) for psi in BANDS_PSI]
        else:
            entries = list(pool.map(prepare_record, records, [controls] * len(records)))
            if protocol == "all_fit":
                jobs = [pool.submit(fit_split, "all", entries, entries, controls, protocol, methods)]
            else:
                key = size if protocol == "holdout_size" else configuration
                jobs = [pool.submit(fit_split, name, train, test, controls, protocol, methods)
                        for name, train, test in grouped_splits(entries, key)]
        results = [job.result() for job in jobs]
    write_csv(out / f"{protocol}{suffix}.csv", [row for rows, _, _ in results for row in rows])
    (out / f"{protocol}{suffix}_optimizer.json").write_text(json.dumps([d for _, d, _ in results], indent=2))
    if protocol == "all_fit":
        write_csv(out / "coverage.csv", coverage(records))
        for name, weights in results[0][2].items():
            np.savez(out / f"{name}.npz", **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/r20_pressure")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--protocol", required=True, choices=("all_fit", "holdout_size",
                        "holdout_configuration", "holdout_pressure"))
    parser.add_argument("--compact-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.data_dir.resolve(), args.out.resolve(), args.workers, args.protocol, args.compact_only)
