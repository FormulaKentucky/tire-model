"""Fit and benchmark the R20 moment heads on held-out sweeps and tire sizes."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import multiprocessing as mp
import sys

import numpy as np
from scipy.optimize import least_squares
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit_pipeline as fp
import r20_geometry as rg
import r20_hierarchical as rh
import r20_moments as rm
import r20_runtime as runtime
import tire_predict as tp
from r20_benchmark import ROOT, SPECS, write_csv
from r20_hierarchical_benchmark import METHODS, fit_all, prepare, robust_square, tensor

MOMENTS = ("mx", "mz")
REGIMES = ("cornering", "straight")
FOLDS = 3
HUBER = .045
NEAR_ZERO_CAMBER = .25


@dataclass
class MomentData:
    tag: str
    regime: str
    geometry: np.ndarray
    angles: tuple
    mx: np.ndarray
    mz: np.ndarray
    pressure: np.ndarray
    folds: np.ndarray


def read_data(tag, regime, data_dir):
    def resolve(path):
        return str(data_dir / Path(path).relative_to("data"))

    if regime == "cornering":
        spec = fp.ALL_SPECS["lat_" + tag]
        files = tuple(replace(f, path=resolve(f.path)) for f in spec.case_files)
        cases = fp.build_cases_lateral(replace(spec, case_files=files))
    else:
        cases = fp.build_cases_straight(tuple(map(resolve, fp._STRAIGHT_PAIRS[tag])),
                                       lambda _: True)
    keys = ("FZ", "SA", "IA", "SL", "MX", "MZ", "P")
    columns = np.array([np.concatenate([c[key].ravel() for c in cases]) for key in keys])
    order = np.random.default_rng(671).permutation(len(cases))
    fold = np.empty(len(cases), dtype=int)
    fold[order] = np.arange(len(cases)) % FOLDS
    group = np.repeat(fold, [len(case["SL"]) for case in cases])
    keep = np.isfinite(columns[:6]).all(axis=0) & (columns[0] < 0)
    fz, alpha, camber, slip, mx, mz, pressure = columns[:, keep]
    if regime == "cornering" and np.any(slip != 0):
        raise ValueError(f"{tag} cornering sweeps contain nonzero slip ratio")
    return MomentData(tag, regime, rg.geometry_for_tag(tag), (-fz, alpha, camber, slip),
                      mx, mz, pressure, group[keep])


def context(data, force_model, *, force_weights=None, aligning=True):
    return rm.force_context(data.geometry, data.tag, *data.angles, force_model=force_model,
                            force_weights=force_weights, aligning=aligning)


def split(data, protocol, key):
    if protocol == "all_fit":
        return np.ones(len(data.folds), dtype=bool)
    if protocol == "holdout_sweep":
        return data.folds != key
    return np.full(len(data.folds), data.tag.split("_")[0] != key)


def stack(data, contexts, family, protocol, key, *, max_rows):
    columns = []
    targets, scales = [], []
    rng = np.random.default_rng(432)
    for d, ctx in zip(data, contexts):
        idx = np.flatnonzero(split(d, protocol, key))
        if not idx.size:
            continue
        y = getattr(d, family)
        scale = np.percentile(np.abs(y[idx]), 95)
        if idx.size > max_rows:
            idx = rng.choice(idx, max_rows, replace=False)
        columns.append({k: v[idx] for k, v in ctx.items()})
        targets.append(y[idx])
        scales.append(np.full(len(idx), max(scale, 1.0)))
    return ({k: np.concatenate([c[k] for c in columns]) for k in columns[0]},
            np.concatenate(targets), np.concatenate(scales))


def mx_design(ctx):
    return ctx["radial_load"][:, None] * np.column_stack((
        np.ones(len(ctx["fy"])), -ctx["camber"], ctx["fy_normalized"]))


def mx_control(ctx, y, scale):
    design = mx_design(ctx)
    design = np.column_stack((design, design * ctx["slip_blend"][:, None]))
    coeff = np.linalg.lstsq(design / scale[:, None], y / scale, rcond=None)[0]
    return coeff.reshape(2, 3).T / np.asarray(rm.MX_Q_SCALE)[:, None]


def mz_control(ctx, y, scale):
    use_arm = bool(np.any(ctx["fx"] != 0))
    n = len(rm.MZ_START) if use_arm else rm.MZ_ARM.start
    start = rm.MZ_START[:n]
    trials = [start.copy() for _ in range(3)]
    trials[1][0] = 0.3
    trials[2][0] = 1.6
    trials[1][5], trials[2][5] = 1.8, .95
    lower = np.full(n, -5.)
    upper = np.full(n, 5.)
    lower[[0, 5, 15]] = [.025, .45, 0.]
    upper[5] = 4.

    def expand(p):
        return p if use_arm else np.pad(p, (0, len(rm.MZ_START) - n))

    def residual(flat):
        return (rm.mz_value(ctx, expand(flat)) - y) / scale

    results = [least_squares(residual, x, bounds=(lower, upper), x_scale="jac",
                            max_nfev=135, ftol=2e-6) for x in trials]
    best = min(results, key=lambda result: result.cost)
    continuation = None
    if best.status == 0:
        continuation = least_squares(residual, best.x, bounds=(lower, upper),
                                     x_scale="jac", max_nfev=350, ftol=2e-6)
        if continuation.cost <= best.cost:
            best = continuation
    diagnostics = dict(active_parameters=n, rank=int(np.linalg.matrix_rank(best.jac)),
                       statuses=[r.status for r in results], selected_status=best.status,
                       nfev=[r.nfev for r in results], cost=float(best.cost),
                       optimality=float(best.optimality),
                       continuation_nfev=None if continuation is None else continuation.nfev)
    return expand(best.x), diagnostics


def mx_book_control(ctx, y, scale, *, camber, near_zero=False):
    if near_zero:
        mask = np.abs(ctx["camber"]) <= np.sin(np.deg2rad(NEAR_ZERO_CAMBER))
        ctx = {key: value[mask] for key, value in ctx.items()}
        y, scale = y[mask], scale[mask]
    count = 7 if camber else 6
    start = rm.MX_BOOK_START[:count]
    low = np.array([-.6, 0., .01, .02, .1, .02, -3.])[:count]
    high = np.array([.6, 2., 3., 14., 4., 12., 3.])[:count]
    trials = [start, np.array([.04, .12, .5, 1., 1.1, 2.5, .4])[:count],
              np.array([-.025, .08, 1.2, 3., 1.8, .8, .6])[:count]]

    def expand(q):
        return q if camber else np.r_[q, 0.]

    def residual(q):
        return (rm.mx_pacejka(ctx, expand(q)) - y) / scale

    results = [least_squares(residual, q, bounds=(low, high), x_scale="jac",
                            max_nfev=90, ftol=2e-6) for q in trials]
    return expand(min(results, key=lambda result: result.cost).x)


def train_head(ctx, y, scale, base, family):
    rng = np.random.default_rng(212)
    size = rm.MX_FEATURE_COUNT if family == "mx" else rm.MZ_FEATURE_COUNT
    values = {
        "input": rng.normal(0, .23, (size, 14)),
        "bias": np.zeros(14),
        "output": np.zeros((14, base.shape[0])),
        "base": base,
    }
    pars = {k: tensor(v.copy()).requires_grad_() for k, v in values.items()}
    ctx = {k: tensor(v) for k, v in ctx.items()}
    target, scale = tensor(y), tensor(scale)
    ref = tensor(base)
    calculate = rm.mx_value if family == "mx" else rm.mz_value
    optimizer = torch.optim.LBFGS(list(pars.values()), line_search_fn="strong_wolfe",
                                  max_iter=125, history_size=12)

    arm_mask = tensor(np.r_[np.ones(rm.MZ_ARM.start), np.zeros(4)]) if (
        family == "mz" and not torch.any(ctx["fx"] != 0)) else None

    def model_params():
        if arm_mask is None:
            return pars
        return {**pars, "base": pars["base"] * arm_mask,
                "output": pars["output"] * arm_mask}

    def closure():
        optimizer.zero_grad()
        model = model_params()
        error = (calculate(ctx, model["base"], model, torch) - target) / scale
        penalty = sum(pars[k].square().mean() for k in ("input", "output", "bias"))
        penalty += (pars["base"] - ref).square().mean()
        loss = robust_square(error, HUBER).mean() + .00012 * penalty
        loss.backward()
        return loss

    optimizer.step(closure)
    result = {k: value.detach().numpy() for k, value in model_params().items()}
    if not all(np.isfinite(v).all() for v in result.values()):
        raise RuntimeError(f"nonfinite {family} weights")
    return result


def mx_direct(data, ctx, train, *, pressure=False):
    design = mx_design(ctx)
    keep = train
    if pressure:
        dpi = np.where(data.pressure > fp.MX_P_MIN, (data.pressure - fp.MX_P_NOM)
                       / fp.MX_P_NOM, 0.0)
        design = np.column_stack((design, design * dpi[:, None]))
        keep = train & (data.pressure > fp.MX_P_MIN)
    beta = np.linalg.lstsq(design[keep], data.mx[keep], rcond=None)[0]
    return design @ beta


def local_controls(data, contexts, family, protocol, key):
    fit = {}
    for tag in sorted({d.tag for d in data}):
        pairs = [(d, ctx) for d, ctx in zip(data, contexts) if d.tag == tag]
        ctx, y, scale = stack(*map(list, zip(*pairs)), family, protocol, key, max_rows=2700)
        if family == "mz":
            fit[tag] = mz_control(ctx, y, scale)
        else:
            fit[tag] = {name: mx_book_control(ctx, y, scale, camber=with_camber)
                        for name, with_camber in (("pacejka", False), ("pacejka_camber", True))}
    return fit


def scores(data, mask, prediction, protocol, key, family, method):
    measured = getattr(data, family)[mask]
    err = prediction[mask] - measured
    return dict(protocol=protocol, fold=key, tire=data.tag, regime=data.regime,
                family=family, method=method, n_rows=len(err),
                sum_squared_error=float(err @ err), sum_abs_error=float(np.abs(err).sum()),
                sum_error=float(err.sum()), p95_measured=float(np.percentile(
                    np.abs(getattr(data, family)), 95)))


def strict_force_model(data_dir, size):
    weights = runtime.load_model("nlls")
    train_ids = [sid for sid in SPECS if sid.split("_")[1] != size]
    controls = {sid: weights[sid][:fp.N_FITTED[SPECS[sid].family]] for sid in train_ids}
    entries = [prepare(sid, data_dir, controls) for sid in train_ids]
    model, _ = fit_all(entries, controls, {"hier_huber": METHODS["hier_huber"]})
    return rh.R20HierarchicalModel(model["hier_huber"])


def run_fold(cases, protocol, key, data_dir):
    torch.set_num_threads(1)
    print(f"{protocol} {key}: preparing force carriers", flush=True)
    force_weights = strict_force_model(data_dir, key) if protocol == "holdout_size" else None
    rows, archive, diagnostics = [], {}, {}
    for family in MOMENTS:
        data = cases
        calculate = rm.mx_value if family == "mx" else rm.mz_value
        contexts = [context(d, "hierarchical", aligning=family == "mz",
                            force_weights=force_weights) for d in data]
        train, y, scale = stack(data, contexts, family, protocol, key, max_rows=2700)
        if family == "mx":
            start = mx_control(train, y, scale)
            book = {name: mx_book_control(train, y, scale, camber=with_camber)
                    for name, with_camber in (("pacejka", False), ("pacejka_camber", True))}
            archive.update({f"mx/{name}": coeff for name, coeff in book.items()})
            zero_camber = mx_book_control(train, y, scale, camber=False, near_zero=True)
        else:
            start, diagnostics["mz_pooled"] = mz_control(train, y, scale)
        head = train_head(train, y, scale, start, family)
        archive.update({f"{family}/{k}": v for k, v in head.items()})
        archive[f"{family}/pooled_base"] = start
        if protocol == "holdout_sweep" or (protocol == "all_fit" and family == "mz"):
            local = local_controls(data, contexts, family, protocol, key)
            if family == "mz":
                diagnostics["mz_direct_same_force"] = {tag: value[1] for tag, value in local.items()}
                archive.update({f"mz/nlls/{tag}": value[0] for tag, value in local.items()})
            else:
                direct = [context(d, "nlls", aligning=False) for d in data]
        for i, (d, ctx) in enumerate(zip(data, contexts)):
            train_mask = split(d, protocol, key)
            test = ~train_mask if protocol != "all_fit" else train_mask
            if not test.any():
                continue
            pred = {"pooled_nlls": calculate(ctx, start),
                    "pinn": calculate(ctx, head["base"], head)}
            if family == "mx":
                pred.update({name: rm.mx_pacejka(ctx, coeff) for name, coeff in book.items()})
            if protocol == "holdout_sweep":
                if family == "mx":
                    pred["direct_nlls"] = mx_direct(d, direct[i], train_mask)
                    pred["direct_nlls_same_force"] = mx_direct(d, ctx, train_mask)
                    pred["direct_nlls_pressure"] = mx_direct(d, direct[i], train_mask, pressure=True)
                    pred.update({name + "_direct": rm.mx_pacejka(ctx, coeff)
                                 for name, coeff in local[d.tag].items()})
                else:
                    pred["direct_nlls_same_force"] = calculate(ctx, local[d.tag][0])
            rows.extend(scores(d, test, value, protocol, key, family, method)
                        for method, value in pred.items())
            if family == "mx":
                near_zero = np.abs(d.angles[2]) <= NEAR_ZERO_CAMBER
                if np.any(test & near_zero):
                    # Score the book's zero-camber formulation in its stated domain.
                    subset = replace(d, regime=d.regime + "_near_zero_camber",
                                     mx=d.mx[near_zero])
                    restricted = {**pred, "pacejka_zero_fit": rm.mx_pacejka(ctx, zero_camber)}
                    rows.extend(scores(subset, test[near_zero], value[near_zero],
                                       protocol, key, family, method)
                                for method, value in restricted.items())
        print(f"{protocol} {key}: {family} completed", flush=True)
    return rows, archive, dict(protocol=protocol, fold=key, **diagnostics)


def summarize(rows):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in ("protocol", "family", "regime", "tire", "method"))
        grouped.setdefault(key, []).append(row)
    output = []
    for key, group in sorted(grouped.items()):
        n = sum(r["n_rows"] for r in group)
        rmse = np.sqrt(sum(r["sum_squared_error"] for r in group) / n)
        summary = dict(zip(("protocol", "family", "regime", "tire", "method"), key))
        summary.update(n_rows=n, rmse_nm=rmse, nrmse_pct=100 * rmse / group[0]["p95_measured"],
                       mae_nm=sum(r["sum_abs_error"] for r in group) / n,
                       bias_nm=sum(r["sum_error"] for r in group) / n)
        output.append(summary)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/moments")
    parser.add_argument("--weights", type=Path, default=rm.WEIGHTS)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    tags = sorted(tp.TIRE_INDEX.values())
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        tasks = [(tag, regime, args.data_dir) for tag in tags for regime in REGIMES
                 if regime == "cornering" or tag in fp._STRAIGHT_PAIRS]
        cases = list(pool.map(read_data, *zip(*tasks)))
        jobs = [("all_fit", "full")]
        jobs += [("holdout_sweep", i) for i in range(FOLDS)]
        jobs += [("holdout_size", size) for size in sorted({t.split("_")[0] for t in tags})]
        tasks = [pool.submit(run_fold, cases, protocol, key, args.data_dir)
                 for protocol, key in jobs]
        results = [future.result() for future in tasks]
    rows = [row for result, _, _ in results for row in result]
    (args.out / "solver_diagnostics.json").write_text(
        json.dumps([diagnostics for _, _, diagnostics in results], indent=2) + "\n")
    write_csv(args.out / "moment_folds.csv", rows)
    write_csv(args.out / "moment_accuracy.csv", summarize(rows))
    np.savez_compressed(args.weights, **results[0][1])


if __name__ == "__main__":
    main()
