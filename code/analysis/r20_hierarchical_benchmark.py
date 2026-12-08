"""Fit and evaluate joint tire-level and sweep-level R20 force models."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
import torch

from r20_benchmark import (ROOT, SPECS, SCALES, load_record, row, train_fold,
                           write_csv)
import fit_pipeline as fp
import r20_geometry as rg
import r20_hierarchical as rh

@dataclass(frozen=True)
class HeadOptions:
    delta: float | None = .045
    hierarchy: bool = True
    use_targets: bool = True
    learn_metric: bool = False
    geometry_local: bool = False
    aspect_only: bool = False
    add_aspect_weight: bool = False
    include_rim_ratio: bool = False
    rim_bandwidth: float | None = None
    pressure: bool = False
    learn_pressure_weight: bool = False
    pressure_geometry: bool = False
    pressure_compact: bool = False
    max_iter: int = 65


METHODS = {
    "flat_l2": HeadOptions(delta=None, hierarchy=False, use_targets=False),
    "flat_huber": HeadOptions(hierarchy=False, use_targets=False),
    "hier_l2": HeadOptions(delta=None),
    "hier_huber_no_targets": HeadOptions(use_targets=False),
    "hier_huber": HeadOptions(),
}
TERM_SCALES = {"lateral": [20, .5, 900, .5, .02, 130],
               "longitudinal": [20, .5, 900, .5, .02, 130],
               "gx": [15, .5, .75, .035],
               "gy": [18, .5, .75, .035, 140]}


# Compact pressure response varies peak friction and stiffness in pure slip,
# and the reduction slope (plus lateral offset for Gy) in combined slip.
PRESSURE_TIRE_TERMS = {"lateral": (0, 1, 4, 5), "longitudinal": (0, 1, 3, 4),
                       "gx": (0, 1), "gy": (0, 1, 9)}
PRESSURE_LOCAL_TERMS = {"lateral": (0, 2), "longitudinal": (0, 2),
                        "gx": (0,), "gy": (0, 4)}


def local_fit(family, conditions, observed, carrier, loading_scale):
    """Identify the sweep's shape with a bounded first pass and weak seed prior."""
    d = max(180.0, np.percentile(np.abs(observed), 95))
    if family not in rg.CARRIER:
        seed = [22, 1.5, d, .4, 0, 0]
        lower = [1, .65, .3 * d, -2, -.055, -.23 * d]
        upper = [160, 2.6, 2.5 * d, 1.15, .055, .23 * d]
    else:
        seed = [12, 1.15, .65, 0]
        lower = [1, .6, -2, -.04]
        upper = [110, 1.95, 1.12, .04]
        if family == "gy":
            seed += [0]
            lower += [-.45 * loading_scale]
            upper += [.45 * loading_scale]
    seed = np.array(seed)
    scale = np.asarray(TERM_SCALES[family])
    _, _, _, slip = conditions

    def terms(params):
        if family == "gy":
            return (*params[:-1], params[-1] * np.tanh(slip / .04))
        return tuple(params)

    def residual(x):
        params = seed + scale * x
        error = (rh.sweep_force(family, terms(params), conditions, carrier) - observed) / loading_scale
        weight = .023 if family in rg.CARRIER else .010
        return np.r_[error, weight * np.sqrt(len(error)) * x]

    result = least_squares(residual, np.zeros(len(seed)),
                           bounds=((lower - seed) / scale, (upper - seed) / scale),
                           max_nfev=55, ftol=3e-5, xtol=3e-5, gtol=3e-5)
    return seed + scale * result.x


def prepare(sid, data_dir, controls):
    return prepare_record(load_record(sid, data_dir), controls)


def prepare_record(record, controls):
    if record.family in rg.CARRIER:
        record = record.with_carrier(controls[SPECS[record.sid].depends_on], record.fz0)
    rng = np.random.default_rng(391)
    targets, indices = [], []
    for seg in np.unique(record.segments):
        ix = np.flatnonzero(record.segments == seg)
        ix_fit = rng.choice(ix, min(len(ix), 100), replace=False)
        conditions = tuple(x[ix_fit] for x in record.conditions)
        pure = record.carrier[0][ix_fit] if record.carrier else None
        target = local_fit(record.family, conditions, record.measured[ix_fit], pure, record.scale)
        ix_train = rng.choice(ix, min(len(ix), 24), replace=False)
        indices.append(ix_train)
        targets.append(np.broadcast_to(target[:, None], (len(target), len(ix_train))))
    ix = np.concatenate(indices)
    target = np.concatenate(targets, axis=1).copy()
    if record.family == "gy":
        target[-1] *= np.tanh(record.conditions[3][ix] / .04)
    return record, ix, target


def tensor(values):
    return torch.as_tensor(np.asarray(values), dtype=torch.float64)


def robust_square(residual, delta):
    if delta is None:
        return residual.square()
    absolute = residual.abs()
    return torch.where(absolute <= delta, residual.square(), delta * (2 * absolute - delta))


def training_batch(record, ix, target, fz0, model):
    values = tuple(a[ix] for a in record.conditions)
    conditions = tuple(tensor(v) for v in values)
    pressure = None if record.pressure is None else record.pressure[ix]
    carriers = []
    for tire_only in (True, False):
        pure = mu_y = None
        if record.family in rg.CARRIER:
            pure_family = rg.CARRIER[record.family]
            terms, _ = model._terms(pure_family, record.geometry, values, tire_only, pressure_kpa=pressure)
            pure = tensor(rh.sweep_force(pure_family, terms, values))
            if record.family == "gy":
                mu_y = tensor(terms[2] / values[0])
        carriers.append((pure, mu_y))
    return (conditions, tensor(record.measured[ix]), tensor(target), record.scale,
            tensor(rh.local_features(record.family, values, fz0)), carriers,
            None if pressure is None else tensor(pressure))


def aspect_scales(options):
    if options.rim_bandwidth is not None:
        return np.array([rh.ASPECT_SCALE[0], options.rim_bandwidth])
    return rh.TIRE_RIM_ASPECT_SCALE if options.include_rim_ratio else rh.ASPECT_SCALE


def fit_heads(family, train, initial, output, options):
    hierarchy, delta = options.hierarchy, options.delta
    base, fz0, centers, head = initial
    coefficients = tensor(np.asarray(SCALES[family]))
    sweep_scale = tensor(rh.LOCAL_SCALE[family])[:, None]
    term_scale = tensor(TERM_SCALES[family])[:, None]
    rbf_head = tensor(head)
    local_count = 8 if family in rg.CARRIER else 6
    local = torch.zeros((len(sweep_scale), local_count), dtype=torch.float64, requires_grad=hierarchy)
    delta_tire = torch.zeros((1 + len(centers), len(base)), dtype=torch.float64, requires_grad=True)
    aspect_scale = aspect_scales(options)
    metric_size = len(aspect_scale) if options.add_aspect_weight else centers.shape[1]
    metric = torch.zeros(metric_size, dtype=torch.float64,
                         requires_grad=options.learn_metric or options.add_aspect_weight)
    local_geometry = torch.zeros((len(centers), len(sweep_scale), 2), dtype=torch.float64,
                                 requires_grad=options.geometry_local)
    pressure_raw = torch.zeros((), dtype=torch.float64, requires_grad=options.learn_pressure_weight)
    tire_pressure = torch.zeros((2, len(base)), dtype=torch.float64, requires_grad=options.pressure)
    local_pressure = torch.zeros((len(sweep_scale), 3), dtype=torch.float64,
                                 requires_grad=options.pressure and hierarchy)
    geometry_pressure = torch.zeros((len(centers), len(base)), dtype=torch.float64,
                                    requires_grad=options.pressure_geometry)
    tire_pressure_mask = torch.ones_like(tire_pressure)
    local_pressure_mask = torch.ones_like(local_pressure)
    if options.pressure_compact:
        tire_pressure_mask.zero_()
        tire_pressure_mask[0, list(PRESSURE_TIRE_TERMS[family])] = 1
        local_pressure_mask.zero_()
        local_pressure_mask[list(PRESSURE_LOCAL_TERMS[family]), 0] = 1
        local_pressure_mask[list(PRESSURE_LOCAL_TERMS[family]), 2] = 1
    model = rh.R20HierarchicalModel(output)
    batches = []
    geom_scale = aspect_scale if options.aspect_only else rg.SCALE_IN
    for r, ix, teacher in train:
        geometry = rh.aspect_features(r.geometry, options.include_rim_ratio) if options.aspect_only else r.geometry
        h = rg.rbf_features(geometry, centers, geom_scale)
        distance_sq = ((geometry - centers) / geom_scale) ** 2
        if options.add_aspect_weight:
            ratios = rh.aspect_features(geometry, options.include_rim_ratio)
            ratio_centers = rh.aspect_features(centers, options.include_rim_ratio)
            distance_sq = ((ratios - ratio_centers) / aspect_scale) ** 2
        batches.append((tensor(np.r_[1.0, h]), tensor(distance_sq),
                        training_batch(r, ix, teacher, fz0, model)))

    variables = [delta_tire, local] if hierarchy else [delta_tire]
    if metric.requires_grad:
        variables.append(metric)
    if options.geometry_local:
        variables.append(local_geometry)
    variables.extend(p for p in (pressure_raw, tire_pressure, local_pressure, geometry_pressure)
                     if p.requires_grad)
    optimizer = torch.optim.LBFGS(variables, lr=1, max_iter=options.max_iter,
                                  line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=2e-9)

    def metric_weights():
        if options.add_aspect_weight:
            return torch.tanh(metric + .15).square()
        return torch.exp(np.log(3) * torch.tanh(metric))

    def local_adapters():
        corrections = .60 * torch.tanh(local_geometry)
        return corrections - corrections.mean(dim=0)

    def pressure_weight():
        return torch.exp(np.log(2) * torch.tanh(pressure_raw))

    def scaled_tire_pressure():
        return torch.tanh(tire_pressure) * coefficients * .35 * tire_pressure_mask

    def scaled_local_pressure():
        return torch.tanh(local_pressure) * local_pressure_mask

    def closure():
        optimizer.zero_grad()
        loss = torch.zeros((), dtype=torch.float64)
        weights = metric_weights() if metric.requires_grad else None
        adaptation = local_adapters() if options.geometry_local else None
        for h, distance_sq, batch in batches:
            if weights is not None:
                kernel = torch.exp(-.5 * (distance_sq @ weights))
                if options.add_aspect_weight:
                    kernel = h[1:] * kernel
                h = torch.cat((h[:1], kernel))
            conditions, observed, reference, force_scale, feature, carriers, pressure = batch
            p = tensor(base) + h[1:] @ rbf_head + (h @ torch.tanh(delta_tire)) * coefficients * .22
            if options.pressure:
                coordinate = rh.pressure_coordinate(pressure, pressure_weight(), xp=torch)
                slopes = scaled_tire_pressure()
                geom_slope = h[1:] @ torch.tanh(geometry_pressure) * coefficients * .16
                p = rh.pressure_parameters(p, slopes, geom_slope, coordinate)
            pure, mu_y = carriers[0]
            tire_terms, _ = rh.sweep_terms(family, p, fz0, conditions, mu_y, xp=torch)
            tire_force = rh.sweep_force(family, tire_terms, conditions, pure, xp=torch)
            tire_loss = robust_square((tire_force - observed) / force_scale, delta).mean()
            if hierarchy:
                pure, mu_y = carriers[1]
                projected, _ = rh.sweep_terms(family, p, fz0, conditions, mu_y, xp=torch)
                response = local @ feature
                if options.geometry_local:
                    response = response + torch.tensordot(h[1:], adaptation, dims=1) @ feature[:2]
                if options.pressure:
                    response = response + scaled_local_pressure() @ rh.local_pressure_features(
                        coordinate, feature[1], xp=torch)
                change = torch.tanh(response)
                terms = rh.adjust_terms(family, projected, change * sweep_scale, conditions, xp=torch)
                pred = rh.sweep_force(family, terms, conditions, pure, xp=torch)
                joint = robust_square((pred - observed) / force_scale, delta).mean()
                congruence = change.square().mean()
                loss = loss + joint + .25 * tire_loss + .0007 * congruence
                if options.use_targets:
                    difference = torch.stack([term - target for term, target in zip(terms, reference)])
                    agreement = robust_square(difference / term_scale, .5).mean()
                    loss = loss + .00045 * agreement
            else:
                loss = loss + tire_loss
        loss = loss / len(batches) + .00025 * delta_tire.square().mean() + .00020 * local.square().mean()
        if weights is not None:
            penalty = weights.square().mean() if options.add_aspect_weight else metric.square().mean()
            loss = loss + .00040 * penalty
        if options.geometry_local:
            loss = loss + .00085 * local_geometry.square().mean()
        if options.pressure:
            loss = loss + .00022 * (tire_pressure.square().mean() + local_pressure.square().mean())
            loss = loss + .0008 * geometry_pressure.square().mean() + .00015 * pressure_raw.square()
        loss.backward()
        return loss

    initial_loss = float(closure().detach())
    optimizer.step(closure)
    final_loss = float(closure().detach())
    if not np.isfinite(final_loss) or final_loss > initial_loss:
        raise RuntimeError(f"{family}/{options} objective failed: {initial_loss} -> {final_loss}")
    mapped = torch.tanh(delta_tire).detach().numpy() * np.asarray(SCALES[family]) * .22
    values = (base + mapped[0], fz0, centers, head + mapped[1:], local.detach().numpy())
    output.update({f"{family}/{name}": np.asarray(value)
                   for name, value in zip(("base", "fz0", "centers", "head", "local"), values)})
    if options.learn_metric:
        output[f"{family}/kernel_weight"] = metric_weights().detach().numpy()
    if options.add_aspect_weight:
        output[f"{family}/aspect_weight"] = metric_weights().detach().numpy()
    if options.geometry_local:
        output[f"{family}/local_geometry"] = local_adapters().detach().numpy()
    if options.pressure:
        output[f"{family}/pressure_weight"] = pressure_weight().detach().numpy()
        output[f"{family}/tire_pressure"] = scaled_tire_pressure().detach().numpy()
        output[f"{family}/local_pressure"] = scaled_local_pressure().detach().numpy()
        if options.pressure_geometry:
            output[f"{family}/geometry_pressure"] = (
                torch.tanh(geometry_pressure) * coefficients * .16).detach().numpy()
    return {"initial_loss": initial_loss, "final_loss": final_loss,
            "iterations": optimizer.state[delta_tire].get("n_iter", 0)}


def fit_all(train, controls, methods=METHODS, *, baseline=None):
    torch.set_num_threads(1)
    baselines = {} if baseline is None else {(False, tuple(rg.SCALE_IN)): baseline}
    records = [r for r, _, _ in train]
    diagnostics, outputs = {}, {}
    for method, options in methods.items():
        output = {"kernel_scale_in": rg.SCALE_IN, "feature_order": np.asarray(rg.FEATURES)}
        scale = aspect_scales(options) if options.aspect_only else rg.SCALE_IN
        geom_key = options.aspect_only, tuple(scale)
        projected = records
        if options.aspect_only:
            output["aspect_scale"] = scale
        if options.add_aspect_weight and options.rim_bandwidth is not None:
            output["aspect_weight_scale"] = aspect_scales(options)
        if geom_key not in baselines:
            if options.aspect_only:
                projected = [replace(r, geometry=rh.aspect_features(r.geometry, options.include_rim_ratio))
                             for r in records]
            baselines[geom_key] = train_fold(projected, controls, prior_strength=.03, geom_scale=scale)
        baseline = baselines[geom_key]
        for family in rg.FAMILIES:
            data = [entry for entry in train if entry[0].family == family]
            diagnostics[f"{method}/{family}"] = fit_heads(
                family, data, baseline[family]["rbf_distilled"], output, options)
        outputs[method] = output
    return outputs, diagnostics


def predict_record(model, record, tire_only=False):
    terms, pure = model._layers(record.family, record.geometry, record.conditions, tire_only, record.pressure)
    return rh.sweep_force(record.family, terms, record.conditions, pure)


def evaluate(data, controls, outputs, protocol):
    rows = []
    for method, output in outputs.items():
        model = rh.R20HierarchicalModel(output)
        for record, ix, target in data:
            pred, tire_force = (predict_record(model, record, tire_only) for tire_only in (False, True))
            item = row(record, pred, protocol, method, record.predict(controls[record.sid]))
            conditions = tuple(value[ix] for value in record.conditions)
            pressure = None if record.pressure is None else record.pressure[ix]
            terms, _ = model._layers(record.family, record.geometry, conditions, False, pressure)
            normalized = np.asarray([p - t for p, t in zip(terms, target)]) / np.asarray(
                TERM_SCALES[record.family])[:, None]
            item["first_pass_terms_rmse_scaled"] = float(np.sqrt(np.mean(normalized ** 2)))
            item["tire_only_rmse_n"] = float(np.sqrt(np.mean((tire_force - record.measured) ** 2)))
            item["joint_to_tire_rmse_n"] = float(np.sqrt(np.mean((pred - tire_force) ** 2)))
            rows.append(item)
    return rows


def fit_split(train, test, controls, protocol, name):
    models, diagnostics = fit_all(train, controls)
    rows = evaluate(test, controls, models, protocol)
    print(f"{protocol} {name} complete", flush=True)
    return rows, diagnostics, models if protocol == "all_fit" else None


def benchmark(data, out, workers, protocol):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "analysis/r20/nlls_controls.npz") as stored:
        controls = {sid: stored[sid][:fp.N_FITTED[spec.family]] for sid, spec in SPECS.items()}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        jobs = [pool.submit(prepare, sid, data, controls) for sid in SPECS]
        entries = [job.result() for job in jobs]
        jobs = []
        if protocol == "all_fit":
            jobs.append(pool.submit(fit_split, entries, entries, controls, protocol, "all"))
        else:
            tag = lambda entry: entry[0].sid.split("_", 1)[1]
            key = (lambda entry: tag(entry).split("_", 1)[0]) if protocol == "holdout_size" else tag
            for name in sorted({key(entry) for entry in entries}):
                train = [entry for entry in entries if key(entry) != name]
                test = [entry for entry in entries if key(entry) == name]
                jobs.append(pool.submit(fit_split, train, test, controls, protocol, name))
        results = [job.result() for job in jobs]
    write_csv(out / f"{protocol}.csv", [record for rows, _, _ in results for record in rows])
    (out / f"{protocol}_optimizer.json").write_text(json.dumps([d for _, d, _ in results], indent=2))
    if protocol == "all_fit":
        for name, weights in results[0][2].items():
            filename = "hierarchical_model.npz" if name == "hier_huber" else f"{name}.npz"
            np.savez(out / filename, **weights)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/r20_hierarchical")
    parser.add_argument("--protocol", choices=("all_fit", "holdout_size", "holdout_configuration"),
                        required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    benchmark(args.data_dir.resolve(), args.out.resolve(), args.workers, args.protocol)
