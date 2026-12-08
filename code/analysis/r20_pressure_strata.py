"""Compare pressure-stratified Pacejka fits and rerun R20 geometry holdouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from r20_benchmark import (BANDS_PSI, ROOT, SPECS, GENERIC, SCALES, load_record,
                           pressure_bands, row, solve_constant, train_fold, with_model_carrier, write_csv)
import fit_pipeline as fp
import r20_geometry as rg
import r20_hierarchical as rh

METHODS = ("nlls_blind", "nlls_by_band", "nlls_by_band_shrunk", "nlls_linear_pressure")
SLOPE_TERMS = {"lateral": (0, 1, 4, 5), "longitudinal": (0, 1, 3, 4),
               "gx": (0, 1), "gy": (0, 1, 9)}
FOLDS = 3


def with_scale(record):
    return replace(record, scale=float(np.percentile(np.abs(record.measured), 95)))


def tag(record):
    return record.sid.split("_", 1)[1]


def sweep_folds(record, bands):
    """Round-robin whole sweeps within each band, shuffled reproducibly."""
    rng = np.random.default_rng(729)
    indices = np.empty(record.measured.size, dtype=int)
    for band in BANDS_PSI:
        segments = rng.permutation(np.unique(record.segments[bands == band]))
        for i, segment in enumerate(segments):
            indices[record.segments == segment] = i % FOLDS
    return indices


def parameter_rows(params, slope, pressure):
    coordinate = (pressure - rh.PRESSURE_NOMINAL_KPA) / rh.PRESSURE_SCALE_KPA
    return params[:, None] + slope[:, None] * coordinate


def pure_carrier(family, pure, fz0, conditions):
    terms, _ = rh.sweep_terms(rg.CARRIER[family], pure, fz0, conditions)
    return (rh.sweep_force(rg.CARRIER[family], terms, conditions), terms[2] / conditions[0])


def predict(record, params):
    family = record.family
    if params.ndim == 1:
        return record.predict(params)
    mu = record.carrier[1] if family == "gy" else None
    pure = record.carrier[0] if record.carrier else None
    terms, _ = rh.sweep_terms(family, params, record.fz0, record.conditions, mu)
    return rh.sweep_force(family, terms, record.conditions, pure)


def with_pure(record, method, pool, band=None):
    if record.family not in rg.CARRIER:
        return record
    parent = SPECS[record.sid].depends_on
    base, fz0, slope = pool[parent][method][band]
    if slope is None:
        return record.with_carrier(base, fz0)
    params = parameter_rows(base, slope, record.pressure)
    return replace(record, fz0=fz0, carrier=pure_carrier(record.family, params, fz0, record.conditions))


def fit_band(record, anchor, *, shrink):
    """Fit a pressure-specific coefficient vector in scaled coordinates."""
    scale = np.asarray(SCALES[record.family])
    sample = record.sample(3000)

    def residual(delta):
        error = (sample.predict(anchor + scale * delta) - sample.measured) / sample.scale
        return np.r_[error / np.sqrt(error.size), shrink * delta]

    result = least_squares(residual, np.zeros(len(anchor)), bounds=(-3, 3), max_nfev=70,
                           ftol=3e-7, gtol=3e-7, xtol=3e-7)
    return anchor + scale * result.x


def fit_linear(records, anchor):
    """Joint non-neural NLLS fit of intercepts and selected linear pressure slopes."""
    samples = [r.sample(5200 if len(records) == 1 else 2200) for r in records]
    family = records[0].family
    scale = np.asarray(SCALES[family])
    indices = np.asarray(SLOPE_TERMS[family])
    n = len(anchor)

    def unpack(vector):
        slope = np.zeros(n)
        slope[indices] = vector[n:] * scale[indices]
        return anchor + scale * vector[:n], slope

    def residual(vector):
        base, slope = unpack(vector)
        errors = [(predict(r, parameter_rows(base, slope, r.pressure)) - r.measured)
                  / (r.scale * np.sqrt(r.measured.size)) for r in samples]
        return np.r_[np.concatenate(errors) / np.sqrt(len(samples)), .013 * vector[:n], .022 * vector[n:]]

    result = least_squares(residual, np.zeros(n + len(indices)), bounds=(-2, 2), max_nfev=100,
                           ftol=2e-7, xtol=2e-7, gtol=2e-7)
    return unpack(result.x)


def fit_specimens(records, train_masks, bands, *, fit_bands=True):
    """Fit each specimen. Parent pure-slip models are fitted before combined slip."""
    pool = {}
    for r in sorted(records, key=lambda rec: rg.FAMILIES.index(rec.family)):
        keep = train_masks[r.sid]
        train = with_scale(r.subset(keep))
        if r.family not in rg.CARRIER:
            train = replace(train, fz0=float(np.mean(train.conditions[0])))
        blind = with_pure(train, "nlls_blind", pool)
        generic = np.asarray(GENERIC[r.family])
        scale = np.asarray(SCALES[r.family])
        rng = np.random.default_rng(112)
        seeds = [generic, *(generic + scale * rng.normal(0, .09, len(scale)) for _ in range(2))]
        base, _ = solve_constant([blind.sample(5500)], seeds, subsample=2100, polish=1,
                                 fit_limit=64, prior_strength=.012)
        models = {"nlls_blind": {None: (base, blind.fz0, None)}}
        linear = with_pure(train, "nlls_linear_pressure", pool)
        intercept, slope = fit_linear([linear], base)
        models["nlls_linear_pressure"] = {None: (intercept, linear.fz0, slope)}
        band_methods = (("nlls_by_band", .006), ("nlls_by_band_shrunk", .045)) if fit_bands else ()
        for method, shrink in band_methods:
            models[method] = {}
            for band in BANDS_PSI:
                selected = keep & (bands[r.sid] == band)
                band_rows = with_scale(r.subset(selected))
                band_rows = with_pure(replace(band_rows, fz0=train.fz0), method, pool, band)
                params = fit_band(band_rows, base, shrink=shrink)
                models[method][band] = (params, band_rows.fz0, None)
        pool[r.sid] = models
    return pool


def score_specimens(records, masks, bands, models):
    predictions = {}
    for r in records:
        keep = masks[r.sid]
        for band in BANDS_PSI:
            target = r.subset(keep & (bands[r.sid] == band))
            for method in METHODS:
                fit_band = None if method in ("nlls_blind", "nlls_linear_pressure") else band
                base, fz0, slope = models[r.sid][method][fit_band]
                work = with_pure(replace(target, fz0=fz0), method, models, fit_band)
                params = base if slope is None else parameter_rows(base, slope, work.pressure)
                predictions[r.sid, band, method] = predict(work, params)
    return predictions


def validate_fold(records, bands, fold_map, fold):
    train = {sid: indices != fold for sid, indices in fold_map.items()}
    test = {sid: ~mask for sid, mask in train.items()}
    models = fit_specimens(records, train, bands)
    print(f"NLLS held-out sweep fold {fold + 1} complete", flush=True)
    return score_specimens(records, test, bands, models)


def export(out, controls):
    arrays = {}
    for sid, methods in controls.items():
        for method, fit_groups in methods.items():
            for band, (params, fz0, slope) in fit_groups.items():
                key = f"{method}/{sid}/{band if band is not None else 'all'}"
                arrays[f"{key}/parameters"] = params
                arrays[f"{key}/fz0"] = np.asarray(fz0)
                if slope is not None:
                    arrays[f"{key}/pressure_slope"] = slope
    np.savez(out / "nlls_controls.npz", **arrays)


def pressure_response(records, controls):
    """Evaluate the non-neural pressure slopes at a common operating point."""
    pressure = np.array([55.0, 96.0])
    conditions = (np.full(2, 900.0), np.full(2, np.tan(np.deg2rad(-4.0))),
                  np.zeros(2), np.full(2, .08))
    rows = []
    for r in records:
        base, fz0, slope = controls[r.sid]["nlls_linear_pressure"][None]
        synthetic = replace(r, conditions=conditions, pressure=pressure, fz0=fz0)
        synthetic = with_pure(synthetic, "nlls_linear_pressure", controls)
        force = predict(synthetic, parameter_rows(base, slope, pressure))
        rows.append({"spec_id": r.sid, "family": r.family, "force_at_55_kpa_n": float(force[0]),
                     "force_at_96_kpa_n": float(force[1]),
                     "change_in_magnitude_n": float(abs(force[1]) - abs(force[0]))})
    return rows


def nlls_run(records, pool, out, bands):
    fold_map = {r.sid: sweep_folds(r, bands[r.sid]) for r in records}
    results = [pool.submit(validate_fold, records, bands, fold_map, i) for i in range(FOLDS)]
    all_masks = {r.sid: np.ones(r.measured.size, dtype=bool) for r in records}
    final = pool.submit(fit_specimens, records, all_masks, bands)
    folds = [job.result() for job in results]
    controls = final.result()
    fitted = score_specimens(records, all_masks, bands, controls)
    rows = []
    for r in records:
        for band in BANDS_PSI:
            keep = bands[r.sid] == band
            data = with_scale(r.subset(keep))
            for method in METHODS:
                key = r.sid, band, method
                pred = np.empty(data.measured.size)
                for i, fold in enumerate(folds):
                    pred[fold_map[r.sid][keep] == i] = fold[key]
                rows.append(dict(row(data, pred, "holdout_sweep", method), pressure_psi=band))
                rows.append(dict(row(data, fitted[key], "all_fit", method), pressure_psi=band))
    write_csv(out / "nlls_accuracy.csv", rows)
    export(out, controls)
    write_csv(out / "pressure_response.csv", pressure_response(records, controls))


def load_records(pool, data):
    return list(pool.map(partial(load_record, data_dir=data, require_pressure=True), SPECS))


def omit_pressure_band(records, bands, band):
    masks = {r.sid: bands[r.sid] != band for r in records}
    models = fit_specimens(records, masks, bands, fit_bands=False)
    rows = []
    for r in records:
        test = with_scale(r.subset(~masks[r.sid]))
        for method in ("nlls_blind", "nlls_linear_pressure"):
            base, fz0, slope = models[r.sid][method][None]
            work = with_pure(replace(test, fz0=fz0), method, models)
            params = base if slope is None else parameter_rows(base, slope, work.pressure)
            rows.append(dict(row(work, predict(work, params), "holdout_pressure", method),
                             pressure_psi=band))
    print(f"NLLS pressure band {band} psi omitted", flush=True)
    return rows


def pooled_linear_carrier(record, models):
    if record.family not in rg.CARRIER:
        return record
    base, fz0, slope = models[rg.CARRIER[record.family]]
    params = parameter_rows(base, slope, record.pressure)
    return replace(record, fz0=fz0, carrier=pure_carrier(record.family, params, fz0, record.conditions))


def train_pooled_linear(train, regularized):
    fits = {}
    for family in rg.FAMILIES:
        base, fz0, _, _ = regularized[family]["pooled"]
        records = [replace(pooled_linear_carrier(r, fits), fz0=fz0) for r in train if r.family == family]
        intercept, slope = fit_linear(records, base)
        fits[family] = intercept, fz0, slope
    return fits


def score_pooled_linear(record, models):
    base, fz0, slope = models[record.family]
    work = replace(pooled_linear_carrier(record, models), fz0=fz0)
    return predict(work, parameter_rows(base, slope, work.pressure))


def score_pooled_or_rbf(record, models, method):
    base, fz0, centers, head = models[record.family][method]
    params = base + rg.rbf_features(record.geometry, centers) @ head
    return with_model_carrier(record, models, method).predict(params, fz0)


def from_band(record, band, bands, fitted):
    work = with_scale(record.subset(bands[record.sid] == band))
    return replace(work, fz0=fitted[record.sid, band][1])


def geometry_fold(name, train, test, bands, fitted, controls, protocol):
    from r20_hierarchical_benchmark import HeadOptions, fit_all, predict_record, prepare_record
    from r20_pressure import COMPACT

    cutoff = .0125 if protocol == "holdout_size" else .14
    prespecified = HeadOptions()
    tuned = HeadOptions(delta=cutoff, geometry_local=True)
    initial = train_fold(train, controls, prior_strength=.03)
    pooled_pressure = train_pooled_linear(train, initial)
    entries = [prepare_record(r, controls) for r in train]
    raw, _ = fit_all(entries, controls, {"hierarchy_all_pressures": prespecified,
                                        "hierarchy_all_pressures_l2": HeadOptions(delta=None),
                                        "hierarchy_compact_pressure": COMPACT["pressure_compact"]},
                     baseline=initial)
    full_models = {key: rh.R20HierarchicalModel(value) for key, value in raw.items()}
    rows = []
    for band in BANDS_PSI:
        train_band = [from_band(r, band, bands, fitted) for r in train]
        test_band = [from_band(r, band, bands, fitted) for r in test]
        local_controls = {r.sid: fitted[r.sid, band][0] for r in train_band}
        initial_band = train_fold(train_band, local_controls, prior_strength=.03)
        entries_band = [prepare_record(r, local_controls) for r in train_band]
        local, _ = fit_all(entries_band, local_controls,
                           {"hierarchy_by_band": prespecified, "hierarchy_by_band_tuned": tuned,
                            "hierarchy_by_band_l2": HeadOptions(delta=None)},
                           baseline=initial_band)
        band_models = {key: rh.R20HierarchicalModel(value) for key, value in local.items()}
        for r in test_band:
            results = {
                "pooled_nlls_all_pressures": score_pooled_or_rbf(r, initial, "pooled"),
                "pooled_nlls_by_band": score_pooled_or_rbf(r, initial_band, "pooled"),
                "pooled_nlls_linear_pressure": score_pooled_linear(r, pooled_pressure),
                "rbf_distilled_all_pressures": score_pooled_or_rbf(r, initial, "rbf_distilled"),
                "rbf_distilled_by_band": score_pooled_or_rbf(r, initial_band, "rbf_distilled"),
                "rbf_force_all_pressures": score_pooled_or_rbf(r, initial, "rbf_force"),
                "rbf_force_by_band": score_pooled_or_rbf(r, initial_band, "rbf_force"),
            }
            for method, model in (full_models | band_models).items():
                results[method] = predict_record(model, r)
            rows.extend(dict(row(r, pred, protocol, method), fold=name, pressure_psi=band)
                        for method, pred in results.items())
    print(f"{protocol} {name} complete", flush=True)
    return rows


def geometry_run(records, pool, out, bands, protocol):
    from tune_r20_geometry import grouped_splits

    with np.load(out / "nlls_controls.npz", allow_pickle=False) as archive:
        fitted = {}
        for r in records:
            for band in BANDS_PSI:
                key = f"nlls_by_band_shrunk/{r.sid}/{band}"
                fitted[r.sid, band] = archive[f"{key}/parameters"], float(archive[f"{key}/fz0"])
    with np.load(ROOT / "analysis/r20/nlls_controls.npz", allow_pickle=False) as archive:
        controls = {sid: archive[sid][:fp.N_FITTED[spec.family]] for sid, spec in SPECS.items()}
    key = (lambda r: tag(r).split("_", 1)[0]) if protocol == "holdout_size" else tag
    # grouped_splits works on arbitrary records when given the appropriate key.
    jobs = [pool.submit(geometry_fold, name, train, test, bands, fitted, controls, protocol)
            for name, train, test in grouped_splits(records, key)]
    write_csv(out / f"{protocol}.csv", [row for job in jobs for row in job.result()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/r20_pressure_strata")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--protocol", default="nlls",
                        choices=("nlls", "holdout_size", "holdout_configuration", "holdout_pressure"))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        records = load_records(pool, args.data_dir.resolve())
        bands = {r.sid: pressure_bands(r) for r in records}
        if args.protocol == "nlls":
            nlls_run(records, pool, out, bands)
        elif args.protocol == "holdout_pressure":
            jobs = [pool.submit(omit_pressure_band, records, bands, band) for band in BANDS_PSI]
            write_csv(out / "nlls_holdout_pressure.csv", [r for job in jobs for r in job.result()])
        else:
            geometry_run(records, pool, out, bands, args.protocol)
