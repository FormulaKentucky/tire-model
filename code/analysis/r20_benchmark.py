"""Benchmark R20 archive, fit direct-force controls and evaluate geometry transfer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
import json
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
sys.path.insert(0, str(CODE))

import fit_pipeline as fp
import r20_geometry as rg

SPECS = {spec.spec_id: spec for spec in fp.ALL_SPECS.values() if spec.family in rg.FAMILIES}
SCALES = {
    "lateral": [2, .3, 10, 1.5, 100, .6, 40, .5, 15, 3, 1, .003, .003,
                .4, .15, .1, .1, 25, .05, .05, 1, 1],
    "longitudinal": [2, .2, 1.5, 50, 25, .7, .003, .003, .5, .4, .2, .05, .05, .05],
    "gx": [10, 2, 150, 1.2, .75, .15, .005],
    "gy": [15, 4, .15, 150, 1.3, .75, .15, .002, .003, .05, .05, .3, 50, 3, 2],
}

GENERIC = {
    "lateral": [2.4, -.25, 10, 1.5, 45, 1, 40, 1.3, 0, -3, -1, .002, 0,
                .4, -.1, 0, 0, -15, .03, 0, 0, 0],
    "longitudinal": [2.3, -.15, 1.65, 50, 15, -.55, 0, 0, .45, -.2, .1, 0, .03, 0],
    "gx": [10, 2, 0, 1.2, .75, .1, .004],
    "gy": [12, 3, -.08, 0, 1.3, .75, 0, 0, 0, -.02, .02, .05, 30, 2, 1],
}


BANDS_PSI = (8, 10, 12, 14)
BAND_EDGES_KPA = np.array((9, 11, 13)) * 6.89476


@dataclass
class Record:
    sid: str
    family: str
    geometry: np.ndarray
    conditions: tuple
    measured: np.ndarray
    segments: np.ndarray
    scale: float
    baseline: np.ndarray
    fz0: float
    carrier: tuple = ()
    pressure: np.ndarray | None = None

    def predict(self, params, fz0=None):
        return rg.force(self.family, params, self.fz0 if fz0 is None else fz0,
                        self.conditions, self.carrier)

    def subset(self, idx):
        return replace(self, conditions=tuple(x[idx] for x in self.conditions),
                       measured=self.measured[idx], segments=self.segments[idx],
                       carrier=tuple(x[idx] for x in self.carrier),
                       pressure=None if self.pressure is None else self.pressure[idx])

    def sample(self, limit):
        if self.measured.size <= limit:
            return self
        idx = np.random.default_rng(2026).choice(self.measured.size, limit, replace=False)
        return self.subset(idx)

    def with_carrier(self, params, fz0):
        return replace(self, fz0=fz0, carrier=rg.carrier_terms(
            self.family, params, fz0, self.conditions))


def load_record(sid, data_dir, *, require_pressure=False):
    spec = SPECS[sid]
    resolve = lambda path: str(data_dir / Path(path).relative_to("data"))
    case_files = tuple(replace(f, path=resolve(f.path)) if isinstance(f, fp.FileSpec)
                       else resolve(f) for f in spec.case_files)
    cases = fp.build_cases(replace(spec, case_files=case_files))
    family = spec.family
    axes = ("FZ", "SA", "IA", "SL", "FY" if family in ("lateral", "gy") else "FX")
    cols = [np.concatenate([np.asarray(seg[k]).ravel() for seg in cases]) for k in axes]
    seg = np.repeat(np.arange(len(cases)), [np.asarray(c["FZ"]).size for c in cases])
    keep = np.isfinite(cols).all(axis=0) & (cols[0] < 0)
    pressure = None
    if require_pressure:
        pressure = np.concatenate([np.asarray(c["P"]).ravel() for c in cases])
        keep &= np.isfinite(pressure) & (pressure > fp.MX_P_MIN)
        pressure = pressure[keep]
    fz, alpha, camber, slip, measured = np.asarray(cols)[:, keep]
    if family in ("lateral", "gy"):
        measured = -measured  # first_pass_y and first_pass_GY use -FY from TTC.
    params = np.load(ROOT / "high_level_params" / "npy" / f"{sid}.npy")
    core = params[:fp.N_FITTED[family]]
    pure = np.load(ROOT / "high_level_params" / "npy" / f"{spec.depends_on}.npy") \
        if family in rg.CARRIER else params
    record = Record(sid, family, rg.geometry_for_tag(sid.split("_", 1)[1]),
                    (-fz, np.tan(np.deg2rad(alpha)), np.sin(np.deg2rad(camber)), slip),
                    measured, seg[keep], np.percentile(np.abs(measured), 95),
                    core, float(pure[-1]), pressure=pressure)
    if family in rg.CARRIER:
        record = record.with_carrier(pure[:-2], pure[-1])
    return record


def pressure_bands(record):
    """Keep each sweep together and tag it by its median measured pressure."""
    result = np.empty(record.measured.size, dtype=int)
    for segment in np.unique(record.segments):
        mask = record.segments == segment
        band = np.searchsorted(BAND_EDGES_KPA, np.median(record.pressure[mask]))
        result[mask] = BANDS_PSI[band]
    return result


def solve_constant(records, seeds, *, subsample, polish, fit_limit=95, prior_strength=0.0):
    family = records[0].family
    scale = np.asarray(SCALES[family])

    def residual(p, recs):
        errors = [(r.predict(p) - r.measured) /
                  (r.scale * np.sqrt(r.measured.size)) for r in recs]
        if prior_strength:
            errors.append(prior_strength * (p - GENERIC[family]) / scale)
        return np.concatenate(errors)

    def cost(p, recs):
        z = residual(p, recs)
        return float(z @ z) if np.all(np.isfinite(z)) else np.inf

    def solve(start, recs, limit, tol):
        result = least_squares(lambda x: residual(start + x * scale, recs),
                               np.zeros(scale.size), bounds=(-20, 20),
                               ftol=tol, xtol=tol, gtol=tol, max_nfev=limit)
        return start + result.x * scale, result.nfev, result.status, result.optimality

    small = [r.sample(subsample) for r in records]
    candidates = [(p, 0, None, None) for p in seeds]
    for p in seeds:
        candidates.append(solve(p, small, fit_limit, 2e-6))
    candidates.sort(key=lambda item: cost(item[0], records))
    ranked = candidates[:polish]
    for p, _, _, _ in ranked:
        candidates.append(solve(p, records, fit_limit, 1e-8))
    p, nfev, status, optimality = min(candidates, key=lambda item: cost(item[0], records))
    return p, {"nfev": nfev, "status": status, "optimality": optimality,
               "starts": len(seeds), "full_polishes": polish,
               "candidate_nrmse_pct": [100 * np.sqrt(cost(item[0], records))
                                       for item in candidates]}


def continue_control(record, params, info):
    """Check capped full-row fits with a second solver in scaled coordinates."""
    scale = np.asarray(SCALES[record.family])
    normalization = record.scale * np.sqrt(record.measured.size)

    def residual(x):
        return (record.predict(params + x * scale) - record.measured) / normalization

    zero = np.zeros_like(params)
    start = residual(zero)
    result = least_squares(residual, zero, method="lm", max_nfev=250,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    accepted = bool(np.all(np.isfinite(result.fun)) and result.fun @ result.fun < start @ start)
    info["continuation"] = {
        "status": result.status, "nfev": result.nfev, "optimality": result.optimality,
        "accepted": accepted, "start_rmse_n": float(np.linalg.norm(start) * record.scale),
        "finish_rmse_n": float(np.linalg.norm(result.fun) * record.scale),
    }
    if accepted:
        return params + result.x * scale
    return params


def fit_control(record):
    rng = np.random.default_rng(208)
    scale = np.asarray(SCALES[record.family])
    generic = np.asarray(GENERIC[record.family])
    seeds = [record.baseline, generic]
    seeds += [seed + rng.normal(0, 0.13, len(seed)) * scale
              for seed in (record.baseline, record.baseline, generic, generic)]
    params, info = solve_constant([record], seeds, subsample=4200, polish=2, fit_limit=110)
    return record.sid, params, info


def metrics(record, pred, teacher=None):
    error = pred - record.measured
    rmse = np.sqrt(np.mean(error ** 2))
    return {"n_rows": len(error), "n_segments": len(np.unique(record.segments)),
            "rmse_n": float(rmse), "nrmse_pct": float(100 * rmse / record.scale),
            "mae_n": float(np.mean(np.abs(error))), "bias_n": float(np.mean(error)),
            "p95_abs_error_n": float(np.percentile(np.abs(error), 95)),
            "teacher_rmse_n": None if teacher is None else float(np.sqrt(np.mean((pred - teacher) ** 2)))}


def row(record, pred, protocol, method, teacher=None):
    return {"protocol": protocol, "family": record.family, "spec_id": record.sid,
            "method": method, **metrics(record, pred, teacher)}


def distill(records, teacher_curves, centers, base, teacher_weight, geom_scale=rg.SCALE_IN):
    """Fit a regularized RBF coefficient head through the Pacejka force law."""
    scale = np.asarray(SCALES[records[0].family])
    features = rg.rbf_features(np.stack([r.geometry for r in records]), centers, geom_scale)
    n_params = len(base)
    penalty = 0.035
    targets = [(1 - teacher_weight) * r.measured + teacher_weight * y
               for r, y in zip(records, teacher_curves)]

    def outputs(x):
        return base + (features @ x.reshape(len(centers), n_params)) * scale

    def residual(x):
        params = outputs(x)
        errors = [(r.predict(p) - y) / (r.scale * np.sqrt(r.measured.size))
                  for r, p, y in zip(records, params, targets)]
        return np.concatenate([*errors, penalty * x])

    def jacobian(x):
        blocks = []
        for r, p, h in zip(records, outputs(x), features):
            current = r.predict(p)
            step = 2e-6
            derivative = np.column_stack([
                (r.predict(p + shift * step) - current) / step
                for shift in np.diag(scale)
            ]) / (r.scale * np.sqrt(r.measured.size))
            blocks.append((derivative[:, None, :] * h[None, :, None]).reshape(len(current), -1))
        return np.vstack([*blocks, penalty * np.eye(x.size)])

    result = least_squares(residual, np.zeros(len(centers) * n_params),
                           jac=jacobian, bounds=(-.65, .65), max_nfev=75,
                           ftol=1e-6, xtol=1e-6, gtol=1e-6)
    return result.x.reshape(len(centers), n_params) * scale


def with_model_carrier(record, models, method, geom_scale=rg.SCALE_IN):
    if record.family in rg.CARRIER:
        base, fz0, centers, head = models[rg.CARRIER[record.family]][method]
        return record.with_carrier(base + rg.rbf_features(record.geometry, centers, geom_scale) @ head, fz0)
    return record


def train_fold(train, controls, *, prior_strength=0.0, geom_scale=rg.SCALE_IN):
    models = {}
    for family in rg.FAMILIES:
        records = [r.sample(1800) for r in train if r.family == family]
        centers = np.stack([r.geometry for r in records])
        if centers.shape[1] == 1:
            centers = np.unique(centers, axis=0)
        if family in rg.CARRIER:
            fz0 = models[rg.CARRIER[family]]["pooled"][1]
        else:
            fz0 = float(np.mean([r.fz0 for r in records]))
        pooled_records = [replace(with_model_carrier(r, models, "pooled", geom_scale), fz0=fz0)
                          for r in records]
        seeds = [np.asarray(GENERIC[family]), *(controls[r.sid] for r in records)]
        base, _ = solve_constant(pooled_records, seeds, subsample=1800, polish=1, fit_limit=55,
                                 prior_strength=prior_strength)
        models[family] = {"pooled": (base, fz0, centers, np.zeros((len(centers), len(base))))}
        teacher_curves = [r.predict(controls[r.sid]) for r in records]
        for method, weight in (("rbf_force", 0.0), ("rbf_distilled", 0.75)):
            head_records = [replace(with_model_carrier(r, models, method, geom_scale), fz0=fz0) for r in records]
            head = distill(head_records, teacher_curves, centers, base, weight, geom_scale)
            models[family][method] = (base, fz0, centers, head)
    return models


def evaluate_fold(test, controls, models, protocol, suffix=""):
    result = []
    for r in test:
        teacher = r.predict(controls[r.sid])
        for method, (base, fz0, centers, head) in models[r.family].items():
            pred = with_model_carrier(r, models, method).predict(
                base + rg.rbf_features(r.geometry, centers) @ head, fz0)
            result.append(row(r, pred, protocol, method + suffix, teacher))
    return result


def save_model(out, models, filename="geometry_model.npz"):
    arrays = {"kernel_scale_in": rg.SCALE_IN, "feature_order": np.asarray(rg.FEATURES)}
    for family, choices in models.items():
        for key, array in zip(("base", "fz0", "centers", "head"), choices["rbf_distilled"]):
            arrays[f"{family}/{key}"] = array
    np.savez(out / filename, **arrays)


def update_carriers(records, controls):
    return [r.with_carrier(controls[SPECS[r.sid].depends_on], r.fz0)
            if r.family in rg.CARRIER else r for r in records]


def fit_controls(pool, records, out, resume):
    pure = [r for r in records if r.family not in rg.CARRIER]
    if resume:
        with np.load(out / "nlls_controls.npz") as saved:
            prior = {r.sid: saved[r.sid][:len(r.baseline)] for r in records}
        info = json.loads((out / "nlls_diagnostics.json").read_text())
    else:
        draft = list(pool.map(fit_control, pure))
        draft_pure = {sid: p for sid, p, _ in draft}
        combined = [r for r in update_carriers(records, draft_pure) if r.family in rg.CARRIER]
        draft.extend(pool.map(fit_control, combined))
        prior = {sid: p for sid, p, _ in draft}
        info = {sid: details for sid, _, details in draft}

    jobs = [pool.submit(resume_control, r, prior[r.sid], info[r.sid]) for r in pure]
    fitted = [job.result() for job in jobs]
    polished_pure = {sid: p for sid, p, _ in fitted}
    records = update_carriers(records, polished_pure)
    jobs = []
    for r in records:
        if r.family in rg.CARRIER:
            carrier = SPECS[r.sid].depends_on
            changed = not np.array_equal(polished_pure[carrier], prior[carrier])
            jobs.append(pool.submit(resume_control, r, prior[r.sid], info[r.sid],
                                    carrier_changed=changed))
    fitted.extend(job.result() for job in jobs)
    return records, fitted


def benchmark(data_dir, out, workers, *, resume_controls=False, controls_only=False):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "pinn" / "pinn_weights.npz") as weights:
        archived = dict(weights)
    exported = json.loads((ROOT / "pinn" / "pinn_predicted.json").read_text())
    for family, tires in exported.items():
        for tag, vec in tires.items():
            np.testing.assert_allclose(rg.checkpoint_params(archived, family, rg.geometry_for_tag(tag)),
                                       vec, rtol=1e-12, atol=1e-12)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        records = list(pool.map(load_record, SPECS, [data_dir] * len(SPECS)))
        checkpoint = {r.sid: rg.checkpoint_params(archived, r.family, r.geometry)
                      for r in records if r.family != "lateral"}
        metrics_rows = []
        for r in records:
            baseline = r.predict(r.baseline)
            metrics_rows.append(row(r, baseline, "archive", "shipped_nlls"))
            if r.sid in checkpoint:
                metrics_rows.append(row(r, r.predict(checkpoint[r.sid]),
                                        "archive", "checkpoint", baseline))
            if r.family == "gx":
                source = SPECS[r.sid].depends_on
                metrics_rows.append(row(r, r.with_carrier(checkpoint[source], r.fz0).predict(
                    checkpoint[r.sid]), "archive", "checkpoint_chain", baseline))
        if not (out / "accuracy.csv").exists():
            write_csv(out / "accuracy.csv", metrics_rows)
        print("Archive benchmark complete", flush=True)
        records, fitted = fit_controls(pool, records, out, resume_controls)
    controls = {sid: p for sid, p, _ in fitted}
    for r in records:
        metrics_rows.append(row(r, r.predict(r.baseline), "refit", "shipped_vector"))
        metrics_rows.append(row(r, r.predict(controls[r.sid]), "refit", "direct_nlls"))
    np.savez(out / "nlls_controls.npz", **{
        r.sid: np.r_[controls[r.sid], r.geometry[0], r.fz0]
        if r.family not in rg.CARRIER else controls[r.sid] for r in records})
    (out / "nlls_diagnostics.json").write_text(json.dumps({sid: info for sid, _, info in fitted}, indent=2))
    write_csv(out / "accuracy.csv", metrics_rows)
    if controls_only:
        return

    train_geometry(out, records, controls, metrics_rows, workers)


def resume_control(record, params, info, *, carrier_changed=False):
    if carrier_changed or (info["status"] == 0 and "continuation" not in info):
        params = continue_control(record, params, info)
    print(f"{record.sid:24} direct fit {metrics(record, record.predict(params))['rmse_n']:7.2f} N",
          flush=True)
    return record.sid, params, info


def train_geometry(out, records, controls, metrics_rows, workers):
    folds = []
    for protocol, key in (("holdout_size", lambda r: r.sid.split("_")[1]),
                          ("holdout_configuration", lambda r: r.sid.split("_", 1)[1])):
        for group in sorted({key(r) for r in records}):
            train = [r for r in records if key(r) != group]
            test = [r for r in records if key(r) == group]
            folds.append((train, test, controls, protocol, group))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        jobs = [pool.submit(run_fold, *fold) for fold in folds]
        for future in jobs:
            metrics_rows.extend(future.result())
        full = pool.submit(train_fold, records, controls).result()
    save_model(out, full)
    metrics_rows.extend(evaluate_fold(records, controls, full, "all_fit"))
    write_csv(out / "accuracy.csv", metrics_rows)


def save_16_inch_predictions(out, full):
    targets = ("160X75_R20_70", "160X75_R20_80")
    np.savez(out / "unmeasured_160x75.npz", **{
        f"{family}/{tag}": np.r_[base + rg.rbf_features(rg.geometry_for_tag(tag), centers) @ head,
                                  rg.geometry_for_tag(tag)[0], fz0]
        if family == "longitudinal"
        else base + rg.rbf_features(rg.geometry_for_tag(tag), centers) @ head
        for family in ("longitudinal", "gx", "gy")
        for base, fz0, centers, head in (full[family]["rbf_distilled"],)
        for tag in targets})


def run_fold(train, test, controls, protocol, group):
    results = evaluate_fold(test, controls, train_fold(train, controls), protocol)
    print(f"{protocol} {group} complete", flush=True)
    return results


def test_regularization(data_dir, out, workers):
    with np.load(out / "nlls_controls.npz") as saved:
        controls = {sid: saved[sid][:fp.N_FITTED[spec.family]] for sid, spec in SPECS.items()}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        records = list(pool.map(load_record, SPECS, [data_dir] * len(SPECS)))
        records = update_carriers(records, controls)
        jobs = []
        for protocol, key in (("holdout_size", lambda r: r.sid.split("_")[1]),
                              ("holdout_configuration", lambda r: r.sid.split("_", 1)[1])):
            for group in sorted({key(r) for r in records}):
                train = [r for r in records if key(r) != group]
                test = [r for r in records if key(r) == group]
                jobs.append(pool.submit(regularized_fold, train, test, controls, protocol))
        rows = [row for job in jobs for row in job.result()]
        full = pool.submit(train_fold, records, controls, prior_strength=.03).result()
    rows.extend(evaluate_fold(records, controls, full, "all_fit", "_prior"))
    write_csv(out / "regularized_accuracy.csv", rows)
    save_model(out, full, "regularized_model.npz")
    save_16_inch_predictions(out, full)


def regularized_fold(train, test, controls, protocol):
    models = train_fold(train, controls, prior_strength=.03)
    return evaluate_fold(test, controls, models, protocol, "_prior")


def polish_archive_carrier(sid, data_dir, archived):
    record = load_record(sid, data_dir)
    checkpoint = rg.checkpoint_params(archived, record.family, record.geometry)
    seeds = [record.baseline, checkpoint, np.asarray(GENERIC[record.family])]
    params, _ = solve_constant([record], seeds, subsample=4200, polish=2, fit_limit=120)
    return row(record, record.predict(params), "archive", "matched_direct_nlls"), params


def archive_carrier_benchmark(data_dir, out, workers):
    """Polish the G layers with the same carrier as the checkpoint comparison."""
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "pinn" / "pinn_weights.npz") as weights:
        archived = dict(weights)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(polish_archive_carrier, sid, data_dir, archived)
                   for sid, spec in SPECS.items() if spec.family in rg.CARRIER]
        results = [job.result() for job in futures]
    write_csv(out / "archive_polish.csv", [r for r, _ in results])
    np.savez(out / "archive_polish.npz", **{r["spec_id"]: p for r, p in results})


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "analysis" / "r20")
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--regularized-only", action="store_true",
                      help="test a pooled prior with the saved direct-force controls")
    mode.add_argument("--archive-polish-only", action="store_true",
                        help="refit only the combined-slip heads with the archived carriers")
    mode.add_argument("--resume-controls", action="store_true",
                      help="continue saved NLLS controls and retrain geometry")
    parser.add_argument("--controls-only", action="store_true",
                        help="stop after the direct force controls")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    data, out = args.data_dir.resolve(), args.out.resolve()
    if args.archive_polish_only:
        archive_carrier_benchmark(data, out, args.workers)
    elif args.regularized_only:
        test_regularization(data, out, args.workers)
    else:
        benchmark(data, out, args.workers, resume_controls=args.resume_controls,
                  controls_only=args.controls_only)
        if not args.controls_only:
            test_regularization(data, out, args.workers)
            archive_carrier_benchmark(data, out, args.workers)
