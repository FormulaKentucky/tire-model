"""Validate pressure corrections while sharing each Pacejka vector across bands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from r20_benchmark import BANDS_PSI, GENERIC, ROOT, SCALES, SPECS, pressure_bands, row, write_csv
from r20_pressure_data import FOLDS, load_records, sweep_folds, tag, with_scale
import r20_geometry as rg
import r20_hierarchical as rh

METHODS = ("shared_blind", "frozen_latent_pressure", "external_pressure")
PRIOR = .018
METHOD_TERMS = {"lateral": 4, "longitudinal": 4, "gx": 2, "gy": 2}


def model_key(record, pooled):
    return record.family if pooled else record.sid


def response_coordinates(record, fz0):
    pressure = np.tanh((record.pressure - rh.PRESSURE_NOMINAL_KPA) / rh.PRESSURE_SCALE_KPA)
    load = np.tanh((record.conditions[0] / fz0 - 1) / .65)
    return pressure, pressure * load


def force(record, params, fz0, response, carrier=()):
    """Modify operating slip and force scale only. The coefficient vector is fixed."""
    family = record.family
    pressure, interaction = response_coordinates(record, fz0)
    fz, alpha, camber, slip = record.conditions
    slip_scale = np.exp(response[0] * pressure + response[1] * interaction)
    if family in ("lateral", "gx"):
        alpha = alpha * slip_scale
    else:
        slip = slip * slip_scale
    conditions = (fz, alpha, camber, slip)
    if family in rg.CARRIER:
        mu = carrier[1] if family == "gy" else None
        terms, _ = rh.sweep_terms(family, params, fz0, conditions, mu)
        return rh.sweep_force(family, terms, conditions, carrier[0]), None
    gain = np.exp(response[2] * pressure + response[3] * interaction)
    terms, mu = rh.sweep_terms(family, params, fz0, conditions)
    return gain * rh.sweep_force(family, terms, conditions), None if mu is None else gain * mu


def carrier_for(record, model, response, pooled):
    if record.family not in rg.CARRIER:
        return ()
    family = rg.CARRIER[record.family]
    sid = family if pooled else SPECS[record.sid].depends_on
    params, fz0 = model[sid]
    return force(replace(record, family=family), params, fz0, response[family])


def fit_latent(samples, carriers, fz0, pressure, start, anchor):
    scale = np.asarray(SCALES[samples[0].family])

    def residual(step):
        vector = start + scale * step
        errors = [(force(r, vector, fz0, pressure, car)[0] - r.measured) /
                  (r.scale * np.sqrt(r.measured.size * len(samples)))
                  for r, car in zip(samples, carriers)]
        return np.r_[np.concatenate(errors), PRIOR * (vector - anchor) / scale]

    result = least_squares(residual, np.zeros(len(start)), bounds=(-8, 8),
                           max_nfev=65, ftol=2e-6, xtol=2e-6, gtol=2e-6)
    params = start + scale * result.x
    error = residual(result.x)
    return params, float(error @ error)


def fit_response(samples, carriers, model, pooled, start):
    """Estimate one external response shared by the family's training specimens."""
    def residual(response):
        errors = []
        for r, carrier in zip(samples, carriers):
            params, fz0 = model[model_key(r, pooled)]
            e = force(r, params, fz0, response, carrier)[0] - r.measured
            errors.append(e / (r.scale * np.sqrt(e.size * len(samples))))
        return np.r_[np.concatenate(errors), .032 * response]

    result = least_squares(residual, start, bounds=(-.65, .65), max_nfev=40,
                           ftol=1e-7, xtol=1e-7, gtol=1e-7)
    return result.x


def fit_model(records, *, pooled, pressure_enabled):
    model, response = {}, {}
    for family in rg.FAMILIES:
        samples = [r.sample(1900 if pooled else 3200) for r in records if r.family == family]
        carriers = [carrier_for(r, model, response, pooled) for r in samples]
        q = np.zeros(METHOD_TERMS[family])
        groups = ([list(range(len(samples)))] if pooled else [[i] for i in range(len(samples))])
        generic = np.asarray(GENERIC[family])
        rng = np.random.default_rng(283)
        starts = [generic, generic + np.asarray(SCALES[family]) * rng.normal(0, .08, len(generic))]
        for group in groups:
            records_in_group = [samples[i] for i in group]
            selected_carriers = [carriers[i] for i in group]
            if family in rg.CARRIER:
                parent = rg.CARRIER[family] if pooled else SPECS[records_in_group[0].sid].depends_on
                fz0 = model[parent][1]
            else:
                fz0 = float(np.mean([np.mean(r.conditions[0]) for r in records_in_group]))
            fits = [fit_latent(records_in_group, selected_carriers, fz0, q, start, generic)
                    for start in starts]
            best = min(fits, key=lambda x: x[1])[0]
            model[model_key(records_in_group[0], pooled)] = best, fz0
        for _ in range(3):
            if pressure_enabled:
                q = fit_response(samples, carriers, model, pooled, q)
            for group in groups:
                key = model_key(samples[group[0]], pooled)
                base, fz0 = model[key]
                fitted, _ = fit_latent([samples[i] for i in group], [carriers[i] for i in group],
                                       fz0, q, base, generic)
                model[key] = fitted, fz0
        if pressure_enabled:
            q = fit_response(samples, carriers, model, pooled, q)
        response[family] = q
    return model, response


def fit_frozen_response(records, latents, pooled):
    """Fit the pressure correction with the pressure-blind latent vectors held fixed."""
    response = {}
    for family in rg.FAMILIES:
        samples = [r.sample(1900 if pooled else 3200) for r in records if r.family == family]
        carriers = [carrier_for(r, latents, response, pooled) for r in samples]
        response[family] = fit_response(samples, carriers, latents, pooled, np.zeros(METHOD_TERMS[family]))
    return latents, response


def predictions(records, masks, bands, trained, pooled):
    result = {}
    for record in records:
        for band in BANDS_PSI:
            keep = masks[record.sid] & (bands[record.sid] == band)
            if not np.any(keep):
                continue
            test = record.subset(keep)
            for method, (model, response) in trained.items():
                vector, fz0 = model[model_key(record, pooled)]
                carrier = carrier_for(test, model, response, pooled)
                pred, _ = force(test, vector, fz0, response[test.family], carrier)
                result[record.sid, band, method] = pred
    return result


def fit_split(train, test, test_masks, bands, fold, pooled):
    blind = fit_model(train, pooled=pooled, pressure_enabled=False)
    models = {
        "shared_blind": blind,
        "frozen_latent_pressure": fit_frozen_response(train, blind[0], pooled),
        "external_pressure": fit_model(train, pooled=pooled, pressure_enabled=True),
    }
    values = predictions(test, test_masks, bands, models, pooled)
    print(f"{fold} complete", flush=True)
    return values, models


def geometry_key(record, protocol):
    return tag(record).split("_", 1)[0] if protocol == "holdout_size" else tag(record)


def export(out, models):
    weights = {}
    for method, (latents, response) in models.items():
        for key, (params, fz0) in latents.items():
            weights[f"{method}/{key}/parameters"] = params
            weights[f"{method}/{key}/fz0"] = np.asarray(fz0)
        for family, q in response.items():
            weights[f"{method}/{family}/external_response"] = q
    np.savez(out / "shared_controls.npz", **weights)


def benchmark(records, out, workers, protocol):
    bands = {r.sid: pressure_bands(r) for r in records}
    all_mask = {r.sid: np.ones(r.measured.size, dtype=bool) for r in records}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        if protocol == "all_fit":
            splits = [("all", records, records, all_mask, False)]
        elif protocol == "holdout_sweep":
            fmap = {r.sid: sweep_folds(r, bands[r.sid]) for r in records}
            splits = [(i, [with_scale(r.subset(fmap[r.sid] != i)) for r in records], records,
                       {r.sid: fmap[r.sid] == i for r in records}, False) for i in range(FOLDS)]
        elif protocol == "holdout_pressure":
            splits = [(band, [with_scale(r.subset(bands[r.sid] != band)) for r in records], records,
                       {r.sid: bands[r.sid] == band for r in records}, False) for band in BANDS_PSI]
        else:
            splits = []
            for name in sorted({geometry_key(r, protocol) for r in records}):
                train = [r for r in records if geometry_key(r, protocol) != name]
                test = [r for r in records if geometry_key(r, protocol) == name]
                splits.append((name, train, test, all_mask, True))
        jobs = [pool.submit(fit_split, train, test, masks, bands, fold, pooled)
                for fold, train, test, masks, pooled in splits]
        results = [job.result() for job in jobs]
    rows = []
    for r in records:
        for band in BANDS_PSI:
            keep = bands[r.sid] == band
            view = with_scale(r.subset(keep))
            for method in METHODS:
                key = r.sid, band, method
                pred = np.empty(view.measured.size)
                filled = np.zeros(view.measured.size, dtype=bool)
                for (_, _, _, masks, _), (values, _) in zip(splits, results):
                    if key in values:
                        use = masks[r.sid][keep]
                        if np.any(filled & use):
                            raise RuntimeError(f"overlapping test rows for {key}")
                        pred[use] = values[key]
                        filled |= use
                if not filled.all():
                    raise RuntimeError(f"missing test rows for {key}")
                rows.append(dict(row(view, pred, protocol, method), pressure_psi=band))
    write_csv(out / f"{protocol}.csv", rows)
    if protocol == "all_fit":
        export(out, results[0][1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/pressure/shared_parameters")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--protocol", choices=("holdout_sweep", "holdout_pressure", "holdout_size",
                                               "holdout_configuration", "all_fit"), required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        records = load_records(pool, args.data_dir.resolve())
    benchmark(records, args.out.resolve(), args.workers, args.protocol)
