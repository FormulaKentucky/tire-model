"""Test learned geometry weights and Huber cutoffs on grouped R20 holdouts."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from r20_hierarchical_benchmark import (ROOT, SPECS, HeadOptions, evaluate, fit_all,
                                       prepare, write_csv)
import fit_pipeline as fp

MODES = {"fixed": (False, False), "metric": (True, False),
         "sweep": (False, True), "both": (True, True)}
GRID_CUTOFFS = (.0125, .025, .035, .045, .060, .090, .14, None)
LOW_CUTOFFS = (.0025, .005, .0075, .010)
CUTOFFS = LOW_CUTOFFS + GRID_CUTOFFS
INNER_CUTOFFS = (.005, .0125, .025, .045, .090, .14, None)


def label(mode, delta):
    return f"{mode}_{'l2' if delta is None else f'{100 * delta:g}pct'}"


def candidates(cutoffs, modes):
    return {label(mode, delta): HeadOptions(delta=delta, learn_metric=MODES[mode][0],
                                           geometry_local=MODES[mode][1])
            for mode in modes for delta in cutoffs}


def configuration(entry):
    return entry[0].sid.split("_", 1)[1]


def size(entry):
    return configuration(entry).split("_", 1)[0]


def grouped_splits(entries, key):
    for name in sorted({key(entry) for entry in entries}):
        yield (name, [e for e in entries if key(e) != name], [e for e in entries if key(e) == name])


def score(rows):
    """Mean normalized RMSE with equal importance for the four force families."""
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(float(row["nrmse_pct"]))
    return float(np.mean([np.mean(v) for v in by_family.values()]))


def summarize(rows):
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    return {method: score(group) for method, group in by_method.items()}


def grid_split(name, train, test, controls, protocol, methods):
    models, _ = fit_all(train, controls, methods)
    rows = evaluate(test, controls, models, protocol)
    print(f"{protocol} {name} ({len(methods)} models)", flush=True)
    return rows


def nested_split(name, train, test, controls):
    methods = candidates(INNER_CUTOFFS, MODES)
    by_method = defaultdict(list)
    for inner, inner_train, inner_test in grouped_splits(train, configuration):
        rows = grid_split(f"{name}/{inner}", inner_train, inner_test, controls, "inner", methods)
        for row in rows:
            by_method[row["method"]].append(row)
    ranking = {method: score(rows) for method, rows in by_method.items()}
    winner = min(ranking, key=ranking.get)
    fixed = min((method for method in ranking if method.startswith("fixed_")), key=ranking.get)
    reference = "fixed_4.5pct"
    chosen = dict.fromkeys((winner, fixed, reference))
    models, _ = fit_all(train, controls, {method: methods[method] for method in chosen})
    rows = []
    for policy, method in (("tune_all", winner), ("tune_cutoff_only", fixed),
                           ("existing_4.5pct", reference)):
        result = evaluate(test, controls, {policy: models[method]}, "nested_holdout_size")
        rows.extend(dict(row, selected_method=method, outer_size=name) for row in result)
    print(f"nested {name} selected {winner}; cutoff-only {fixed}", flush=True)
    return rows, {"size": name, "selected": winner, "cutoff_only": fixed, "inner_scores": ranking}


def load_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_data(pool, data):
    with np.load(ROOT / "analysis/r20/nlls_controls.npz", allow_pickle=False) as stored:
        controls = {sid: stored[sid][:fp.N_FITTED[spec.family]] for sid, spec in SPECS.items()}
    paths = [data] * len(SPECS)
    entries = list(pool.map(prepare, SPECS, paths, [controls] * len(SPECS)))
    return entries, controls


def run(data, out, workers, protocol, modes, low_cutoffs=False):
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        entries, controls = load_data(pool, data)
        if protocol == "refit":
            refit(entries, controls, out)
            return
        if protocol == "nested_holdout_size":
            jobs = [pool.submit(nested_split, name, train, test, controls)
                    for name, train, test in grouped_splits(entries, size)]
            results = [job.result() for job in jobs]
            write_csv(out / f"{protocol}.csv", [row for rows, _ in results for row in rows])
            (out / "nested_selection.json").write_text(json.dumps([d for _, d in results], indent=2))
            return
        key = size if protocol == "holdout_size" else configuration
        batches = list(grouped_splits(entries, key))
        cutoffs = LOW_CUTOFFS if low_cutoffs else GRID_CUTOFFS
        jobs = [pool.submit(grid_split, name, train, test, controls, protocol,
                            candidates(cutoffs, (mode,)))
                for mode in modes for name, train, test in batches]
        rows = [row for job in as_completed(jobs) for row in job.result()]
    rows.sort(key=lambda r: (r["method"], r["spec_id"]))
    suffix = "_low" if low_cutoffs else ""
    write_csv(out / f"{protocol}_{'-'.join(modes)}{suffix}.csv", rows)


def load_grid(out, protocol):
    stem = f"{protocol}_{'-'.join(MODES)}"
    return load_rows(out / f"{stem}.csv") + load_rows(out / f"{stem}_low.csv")


def refit(entries, controls, out):
    size_scores = summarize(load_grid(out, "holdout_size"))
    rim_scores = summarize(load_grid(out, "holdout_configuration"))
    size_winner = min(size_scores, key=size_scores.get)
    rim_winner = min(rim_scores, key=rim_scores.get)
    weighted = min((m for m in size_scores if m.startswith(("metric_", "both_"))),
                   key=size_scores.get)
    candidates_by_file = {
        "whole_size_candidate": size_winner,
        "rim_candidate": rim_winner,
        "weighted_geometry_candidate": weighted,
    }
    tuned_methods = candidates(CUTOFFS, MODES)
    selected = {method: tuned_methods[method] for method in candidates_by_file.values()}
    models, _ = fit_all(entries, controls, selected)
    for name, method in candidates_by_file.items():
        delta = selected[method].delta
        np.savez(out / f"{name}.npz", **models[method],
                 candidate=np.asarray(method), huber_cutoff=np.nan if delta is None else delta)
    write_csv(out / "all_fit.csv", evaluate(entries, controls, models, "all_fit"))
    (out / "refit_selection.json").write_text(json.dumps({
        "exports": candidates_by_file,
        "criterion": "mean per-family normalized RMSE on the named exploratory grid",
        "whole_size_scores": size_scores,
        "rim_config_scores": rim_scores,
    }, indent=2))
    print(f"refit {candidates_by_file}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/r20_geometry_tuning")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--protocol", choices=("holdout_size", "holdout_configuration",
                                              "nested_holdout_size", "refit"), required=True)
    parser.add_argument("--modes", nargs="+", choices=tuple(MODES), default=tuple(MODES))
    parser.add_argument("--low-cutoffs", action="store_true", help="test cutoffs below 1.25%%")
    args = parser.parse_args()
    if args.low_cutoffs and args.protocol not in ("holdout_size", "holdout_configuration"):
        parser.error("--low-cutoffs is only valid for the grid holdouts")
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args.data_dir.resolve(), args.out.resolve(), args.workers, args.protocol, args.modes, args.low_cutoffs)
