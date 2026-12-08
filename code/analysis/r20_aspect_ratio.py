"""Benchmark the R20 hierarchy using tire and optional rim aspect ratios."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path

import numpy as np

from tune_r20_geometry import (ROOT, HeadOptions, configuration, evaluate, fit_all,
                               grid_split, grouped_splits, label, load_data, size, write_csv)

CUTOFFS = (.0125, .045, .14)
ASPECT_ONLY = {
    label(mode, delta): HeadOptions(delta=delta, learn_metric=learn, geometry_local=True,
                                    aspect_only=True)
    for mode, learn in (("aspect_fixed", False), ("aspect_weighted", True))
    for delta in CUTOFFS
}
ADDED_ASPECT = {
    label("aspect_added", delta): HeadOptions(delta=delta, geometry_local=True, add_aspect_weight=True)
    for delta in CUTOFFS
}


def run(data, out, workers, added_only, include_rim, bandwidth_sweep):
    methods = ADDED_ASPECT if added_only else ASPECT_ONLY | ADDED_ASPECT
    if include_rim:
        methods = {name.replace("aspect_", "tire_rim_", 1): replace(options, include_rim_ratio=True)
                   for name, options in methods.items()}
    suffix = "_added" if added_only else ""
    if bandwidth_sweep:
        methods = {
            label(f"tire_rim_bw{bw:g}", delta): HeadOptions(delta=delta, geometry_local=True,
                                                          aspect_only=True, include_rim_ratio=True,
                                                          rim_bandwidth=bw)
            for bw in (.20, .35, .60) for delta in (.0125, .045)
        }
        suffix = "_bandwidth"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        entries, controls = load_data(pool, data)
        jobs = {}
        for protocol, key in (("holdout_size", size), ("holdout_configuration", configuration)):
            jobs[protocol] = [
                pool.submit(grid_split, name, train, test, controls, protocol, methods)
                for name, train, test in grouped_splits(entries, key)
            ]
        full_methods = {name: options for name, options in methods.items() if options.delta == .045}
        full = pool.submit(fit_all, entries, controls, full_methods)
        for protocol, folds in jobs.items():
            write_csv(out / f"{protocol}{suffix}.csv", [row for job in folds for row in job.result()])
        models, _ = full.result()
    write_csv(out / f"all_fit{suffix}.csv", evaluate(entries, controls, models, "all_fit"))
    for name, model in models.items():
        mode = name.rsplit("_", 1)[0]
        np.savez(out / f"{mode}.npz", **model, huber_cutoff=np.asarray(full_methods[name].delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--added-only", action="store_true")
    mode.add_argument("--rim-bandwidth-sweep", action="store_true", help="test weaker rim-ratio influence")
    parser.add_argument("--include-rim", action="store_true", help="also use rim width / rim diameter")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    include_rim = args.include_rim or args.rim_bandwidth_sweep
    folder = "r20_rim_aspect_ratio" if include_rim else "r20_aspect_ratio"
    out = args.out if args.out is not None else ROOT / "analysis" / folder
    run(args.data_dir.resolve(), out.resolve(), args.workers, args.added_only, include_rim, args.rim_bandwidth_sweep)
