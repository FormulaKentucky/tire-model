"""Fit analytical pressure residuals to fixed R20 Pacejka predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from r20_benchmark import BANDS_PSI, ROOT, SPECS, Record, pressure_bands, row, write_csv
from r20_pressure_data import FOLDS, load_records, sweep_folds, with_scale
from r20_shared_pressure import fit_model, geometry_key
import r20_geometry as rg
import r20_hierarchical as rh

METHODS = ("baseline", "pressure_only", "linear", "quadratic", "geometry_quadratic",
           "specimen_quadratic")
PROTOCOLS = ("holdout_sweep", "holdout_pressure", "holdout_configuration", "holdout_size",
             "holdout_size_pressure", "all_fit", "pooled_fit")


def pressure_coordinate(record):
    return (record.pressure - rh.PRESSURE_NOMINAL_KPA) / rh.PRESSURE_SCALE_KPA


def latent_sources(record, family, latents, pooled, donors):
    if not pooled:
        key = record.sid if record.family == family else SPECS[record.sid].depends_on
        return [(1.0, *latents[key])]
    base = latents[family]
    if donors is None:
        return [(1.0, *base)]
    training = donors[family]
    kernels = rg.rbf_features(record.geometry, np.stack([r.geometry for r in training]))
    support = .5 * float(np.max(kernels))
    donor_weights = kernels * (support / kernels.sum()) if support else kernels
    return [(1.0 - support, *base), *((w, *latents[r.sid]) for w, r in zip(donor_weights, training))]


def pure_baseline(record, family, latents, pooled, donors):
    value, friction = 0.0, 0.0
    sources = latent_sources(record, family, latents, pooled, donors)
    for weight, params, fz0 in sources:
        terms, mu = rh.sweep_terms(family, params, fz0, record.conditions)
        value += weight * rh.sweep_force(family, terms, record.conditions)
        if mu is not None:
            friction += weight * mu
    return value, friction, sources[0][2]


def combined_baseline(record, pure, mu, latents, pooled, donors):
    family = record.family
    sources = latent_sources(record, family, latents, pooled, donors)
    baseline, gain = 0.0, 0.0
    for weight, params, fz0 in sources:
        terms, _ = rh.sweep_terms(family, params, fz0, record.conditions, mu)
        value = rh.sweep_force(family, terms, record.conditions, pure)
        baseline += weight * value
        offset = rh.sweep_force(family, terms, record.conditions, np.zeros_like(pure))
        gain += weight * (rh.sweep_force(family, terms, record.conditions, np.ones_like(pure)) - offset)
    return baseline, gain, sources[0][2]


@dataclass
class ResidualLaw:
    """Weighted ridge normal equations from the residuals, one block per specimen."""

    geometries: np.ndarray
    gram: np.ndarray
    rhs: np.ndarray
    penalties: np.ndarray
    spatial: bool = False
    specimen: bool = False

    def coefficients(self, geometry):
        count = len(self.geometries)
        w = np.full(count, 1 / count)
        if self.spatial:
            distance = (self.geometries - geometry) / rg.SCALE_IN
            similarity = np.exp(-.5 * np.sum(distance ** 2, axis=1))
            # Borrow across configurations even when the target has weak support.
            w = (.20 + similarity) / np.sum(.20 + similarity)
        if self.specimen:
            same = np.all(self.geometries == geometry, axis=1)
            if np.any(same):
                w = .45 * w + .55 * same / same.sum()
        g = np.tensordot(w, self.gram, axes=1) + np.diag(self.penalties ** 2)
        b = w @ self.rhs
        return np.linalg.solve(g, b)


def basis(record, family, baseline, fz0, method, pure=None):
    """Dimensioned features for a pressure residual with zero nominal correction."""
    q = pressure_coordinate(record)
    if method == "pressure_only":
        return fz0 * np.column_stack((q, q ** 2)), np.array([.02, .045])
    fz, alpha, _, slip = record.conditions
    coordinate = alpha if family in ("lateral", "gx") else slip
    normalized_slip = coordinate / .08
    if family in rg.CARRIER:
        features = np.column_stack((baseline - pure,
                                    pure * normalized_slip ** 2 / (1 + normalized_slip ** 2)))
    else:
        near_center = fz * normalized_slip / (1 + normalized_slip ** 2)
        load = np.tanh((fz / fz0 - 1) / .65)
        features = np.column_stack((baseline, near_center, baseline * load))
    linear = q[:, None] * features
    n = features.shape[1]
    if method == "linear":
        return linear, np.full(n, .019)
    return np.column_stack((linear, q[:, None] * linear)), np.r_[np.full(n, .019), np.full(n, .045)]


def prepare_prediction(record, latents, pooled, laws, method, donors):
    family = record.family
    if family not in rg.CARRIER:
        baseline, _, fz0 = pure_baseline(record, family, latents, pooled, donors)
        return baseline, baseline, fz0, None

    pure_family = rg.CARRIER[family]
    pure, mu, pure_fz0 = pure_baseline(record, pure_family, latents, pooled, donors)
    baseline, gain, fz0 = combined_baseline(record, pure, mu, latents, pooled, donors)
    if method in ("baseline", "pressure_only"):
        return baseline, baseline, fz0, pure

    design, _ = basis(record, pure_family, pure, pure_fz0, method)
    pure_delta = design @ laws[pure_family].coefficients(record.geometry)
    return baseline, baseline + gain * pure_delta, fz0, pure


def fit_laws(records, latents, pooled, method, donors=None):
    laws = {}
    for family in rg.FAMILIES:
        geometries, gram, rhs = [], [], []
        for record in (r.sample(4200) for r in records if r.family == family):
            baseline, upstream, fz0, pure = prepare_prediction(record, latents, pooled, laws, method, donors)
            design, penalty = basis(record, family, baseline, fz0, method, pure)
            normalizer = record.scale * np.sqrt(record.measured.size)
            x = design / normalizer
            residual = (record.measured - upstream) / normalizer
            geometries.append(record.geometry)
            gram.append(x.T @ x)
            rhs.append(x.T @ residual)
        laws[family] = ResidualLaw(np.asarray(geometries), np.asarray(gram), np.asarray(rhs),
                                   penalty, spatial=method in ("geometry_quadratic", "specimen_quadratic"),
                                   specimen=method == "specimen_quadratic")
    return laws


def predict(record, latents, pooled, laws, method, donors=None):
    baseline, upstream, fz0, pure = prepare_prediction(record, latents, pooled, laws, method, donors)
    if method == "baseline":
        return baseline
    x, _ = basis(record, record.family, baseline, fz0, method, pure)
    return upstream + x @ laws[record.family].coefficients(record.geometry)


def fit_split(name, train, test, masks, bands, pooled, geometry_base):
    latents, _ = fit_model(train, pooled=pooled, pressure_enabled=False)
    donors = None
    if geometry_base:
        candidates, _ = fit_model(train, pooled=False, pressure_enabled=False)
        latents.update(candidates)
        donors = {family: [r for r in train if r.family == family] for family in rg.FAMILIES}
    laws = {method: fit_laws(train, latents, pooled, method, donors) for method in METHODS[1:]}
    scores = {}
    for r in test:
        for band in BANDS_PSI:
            keep = masks[r.sid] & (bands[r.sid] == band)
            if np.any(keep):
                selected = r.subset(keep)
                for method in METHODS:
                    score = predict(selected, latents, pooled, laws.get(method), method, donors)
                    scores[r.sid, band, method] = score
    print(f"{name} complete", flush=True)
    return scores, (latents, laws, donors)


def export(out, result, records, protocol, geometry_base):
    latents, laws, donors = result
    arrays = {"pressure_nominal_kpa": np.asarray(rh.PRESSURE_NOMINAL_KPA),
              "pressure_scale_kpa": np.asarray(rh.PRESSURE_SCALE_KPA)}
    for sid, (params, fz0) in latents.items():
        arrays[f"{sid}/parameters"] = params
        arrays[f"{sid}/fz0"] = np.asarray(fz0)
    for method, families in laws.items():
        for family, law in families.items():
            for label in ("geometries", "gram", "rhs", "penalties", "spatial", "specimen"):
                arrays[f"{method}/{family}/{label}"] = np.asarray(getattr(law, label))
    if donors is not None:
        for family, training in donors.items():
            arrays[f"{family}/donor_ids"] = np.asarray([r.sid for r in training])
            arrays[f"{family}/donor_geometries"] = np.stack([r.geometry for r in training])
    name = ("measured" if protocol == "all_fit" else "geometry" if geometry_base else "pooled")
    np.savez(out / f"{name}_residual_models.npz", **arrays)
    rows = []
    for method, families in laws.items():
        for r in records:
            coef = families[r.family].coefficients(r.geometry)
            for i, value in enumerate(coef):
                rows.append({"method": method, "family": r.family, "spec_id": r.sid,
                             "coefficient_index": i, "value": value})
    write_csv(out / ("residual_coefficients.csv" if protocol == "all_fit"
                     else f"{name}_residual_coefficients.csv"), rows)


def load_calibration(path):
    """Read numerical coefficients for the frozen baseline and residual laws."""
    with np.load(path, allow_pickle=False) as data:
        latents = {key.split("/")[0]: (data[key], float(data[key.replace("/parameters", "/fz0")]))
                   for key in data.files if key.endswith("/parameters")}
        laws = {}
        for method in METHODS[1:]:
            laws[method] = {}
            for family in rg.FAMILIES:
                prefix = f"{method}/{family}"
                laws[method][family] = ResidualLaw(
                    *(data[f"{prefix}/{field}"] for field in ("geometries", "gram", "rhs", "penalties")),
                    spatial=bool(data[f"{prefix}/spatial"]), specimen=bool(data[f"{prefix}/specimen"]))
        donors = None
        if "lateral/donor_ids" in data:
            donors = {family: [SimpleNamespace(sid=sid, geometry=g) for sid, g in zip(
                data[f"{family}/donor_ids"], data[f"{family}/donor_geometries"])]
                for family in rg.FAMILIES}
    return latents, laws, donors


def predict_conditions(calibration, family, geometry, fz, *, pressure_kpa, slip_angle_deg=0.0,
                       camber_deg=0.0, slip_ratio=0.0, method="linear", specimen_id=None):
    """Evaluate the non-neural calibration, with pressure in kPa and force in N."""
    latents, laws, donors = calibration
    geometry = np.asarray(geometry, dtype=float)
    if geometry.shape != (4,) or not np.all(np.isfinite(geometry) & (geometry > 0)):
        raise ValueError(f"expected four positive inch dimensions in order {rg.FEATURES}")
    if (specimen_id is None) != (family in latents):
        raise ValueError("use a specimen ID with the measured calibration and omit it with a pooled calibration")
    if specimen_id is not None and SPECS[specimen_id].family != family:
        raise ValueError("specimen ID and force family do not match")
    values = np.broadcast_arrays(np.asarray(fz, dtype=float), np.tan(np.deg2rad(slip_angle_deg)),
                                 np.sin(np.deg2rad(camber_deg)), np.asarray(slip_ratio),
                                 rh.validated_pressure(pressure_kpa))
    shape = values[0].shape
    fz, alpha, camber, slip, pressure = (x.reshape(-1) for x in values)
    if not np.all(np.isfinite(fz) & (fz > 0)):
        raise ValueError("fz must be positive and finite")
    key = family if specimen_id is None else specimen_id
    params, fz0 = latents[key]
    record = Record(key, family, geometry, (fz, alpha, camber, slip), np.empty(0),
                    np.empty(0), 1.0, params, fz0, pressure=pressure)
    return predict(record, latents, specimen_id is None, laws.get(method), method, donors).reshape(shape)


def build_splits(records, bands, protocol):
    whole = {r.sid: np.ones(r.measured.size, dtype=bool) for r in records}
    if protocol in ("all_fit", "pooled_fit"):
        return [("all", records, records, whole, protocol == "pooled_fit")]
    if protocol == "holdout_sweep":
        folds = {r.sid: sweep_folds(r, bands[r.sid]) for r in records}
        return [(i, [with_scale(r.subset(folds[r.sid] != i)) for r in records], records,
                 {r.sid: folds[r.sid] == i for r in records}, False) for i in range(FOLDS)]
    if protocol == "holdout_pressure":
        return [(p, [with_scale(r.subset(bands[r.sid] != p)) for r in records], records,
                 {r.sid: bands[r.sid] == p for r in records}, False) for p in BANDS_PSI]

    kind = "holdout_configuration" if protocol == "holdout_configuration" else "holdout_size"
    groups = sorted({geometry_key(r, kind) for r in records})
    splits = []
    for group in groups:
        train = [r for r in records if geometry_key(r, kind) != group]
        test = [r for r in records if geometry_key(r, kind) == group]
        if protocol == "holdout_size_pressure":
            for p in BANDS_PSI:
                splits.append((f"{group}/{p}", [with_scale(r.subset(bands[r.sid] != p)) for r in train],
                               test, {r.sid: bands[r.sid] == p for r in test}, True))
        else:
            splits.append((group, train, test, whole, True))
    return splits


def benchmark(records, out, workers, protocol, geometry_base):
    bands = {r.sid: pressure_bands(r) for r in records}
    splits = build_splits(records, bands, protocol)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        jobs = [pool.submit(fit_split, name, train, test, masks, bands, pooled, geometry_base)
                for name, train, test, masks, pooled in splits]
        results = [job.result() for job in jobs]
    rows = []
    for record in records:
        for band in BANDS_PSI:
            keep = bands[record.sid] == band
            view = with_scale(record.subset(keep))
            for method in METHODS:
                key = record.sid, band, method
                pred = np.empty(view.measured.size)
                filled = np.zeros(view.measured.size, dtype=bool)
                for (_, _, _, masks, _), (values, _) in zip(splits, results):
                    if key not in values:
                        continue
                    use = masks[record.sid][keep]
                    if np.any(filled & use):
                        raise RuntimeError(f"overlapping test rows for {key}")
                    pred[use] = values[key]
                    filled |= use
                if not filled.all():
                    raise RuntimeError(f"missing test rows for {key}")
                rows.append(dict(row(view, pred, protocol, method), pressure_psi=band))
    suffix = "_geometry" if geometry_base else ""
    write_csv(out / f"{protocol}{suffix}.csv", rows)
    if protocol in ("all_fit", "pooled_fit"):
        export(out, results[0][1], records, protocol, geometry_base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis/pressure/analytical_residual")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--protocol", choices=PROTOCOLS, required=True)
    parser.add_argument("--geometry-baseline", action="store_true",
                        help="blend frozen donor Pacejka curves with the pooled baseline")
    args = parser.parse_args()
    if args.geometry_baseline and args.protocol not in (
            "holdout_size", "holdout_configuration", "holdout_size_pressure", "pooled_fit"):
        parser.error("--geometry-baseline requires a geometry holdout or pooled_fit")
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        records = load_records(pool, args.data_dir.resolve())
    benchmark(records, args.out.resolve(), args.workers, args.protocol, args.geometry_baseline)
