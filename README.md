# R20 tire model

Predict steady-state tire forces and moments with Pacejka equations calibrated
against Calspan TTC Round 9 data. The NumPy prediction API includes direct fits
for measured configurations and geometry models for estimating forces on an
unmeasured R20 tire and rim.

## Predict forces

From the repository root, run Python with `PYTHONPATH=code`. The runtime needs
only NumPy.

```python
import tire_predict as tp

fy = tp.lateral_force(900, 4, tire="160X75_R20_70", model="nlls")
geometry = (19.0, 6.5, 10.0, 7.0)  # Overall diameter, section width, rim diameter, rim width (in)
fx, fy = tp.combined_force(900, 4, 0.08, geometry=geometry)
coverage = tp.force_model_coverage(geometry=geometry)
```

## Model selection and current validation

Choose by geometry and by the channel you need. Pass `tire=` for a measured
configuration or `geometry=` for a new one. Explicit geometry selects
`model="hierarchical"` by default. Use `force_model_coverage()` to check
the nearest measured setup for each force channel. [Usage guide](code/USAGE.md)

| R20 configuration | Lateral, longitudinal and combined forces | Overturning moment (Mx) | Aligning moment (Mz) |
|---|---|---|---|
| Measured tire and rim, with data for the operating regime | Use `model="nlls"` for each measured force channel. | For cornering, use the named-tire calibration and pass `pressure_kpa` when known. For straight-line sweeps, use `model="hierarchical"`. | Use `model="nlls"` for cornering. Use `model="hierarchical"` for straight-line sweeps and compare it with the per-tire NLLS fit. |
| Measured tire size, new rim width | Start with `model="hierarchical"`. Use `model="rim_candidate"` to check sensitivity to the fit. | Provisionally use the unseen-size guidance below. | Provisionally use the unseen-size guidance below. |
| Unseen tire size | Start with `model="hierarchical"` and compare with regularized `model="pooled"`. | Use `model="hierarchical"` for cornering and `model="pooled"` for straight-line sweeps. | Use `model="pooled"` for cornering. Compare `model="hierarchical"` and `model="pooled"` for straight-line sweeps. |

Both 16.0×7.5–10 configurations have measured lateral force and cornering
moments. Their longitudinal force, combined-slip forces and straight-line
moments require extrapolation. Use the transfer models for those channels.

- **Forces.** The 4.5% Huber hierarchy scored **8.13%** mean normalized RMSE
  on whole-size holdouts, compared with **8.68%** for pooled NLLS and
  **8.39%** for the tire-level `rbf` model. The `hierarchical_l2` fit had
  the lowest combined Fx error in that comparison. The exploratory
  `whole_size_candidate` and `rim_candidate` scored 8.05% on size holdouts
  and 6.25% on configuration holdouts, respectively. The shipped force
  models are pressure-blind. [Force results](analysis/MODEL_STATUS.md)
- **Mx.** The pressure-aware named-tire calibration scored **8.13%** on
  held-out cornering sweeps. On whole-size holdouts, the hierarchy led in
  cornering at **13.85%** and the basic pooled QSX fit led on straight-line
  sweeps at **42.52%**. The experimental `pacejka` and `pacejka_camber`
  variants both scored higher errors than the basic pooled fit.
  [Moment results](analysis/moments/REPORT.md)
- **Mz.** The corrected per-tire NLLS fit led on held-out cornering sweeps
  at **16.09%**, and the PINN led on held-out straight-line sweeps at
  **36.57%**. On whole-size holdouts, pooled NLLS led in cornering at
  **33.66%**. Straight-line errors were **43.33%** for the PINN and
  **43.45%** for pooled NLLS across two measured sizes. Use `model="legacy"`
  to reproduce the original cornering calibration.
  [Moment results](analysis/moments/REPORT.md)

## Repository layout

- `code/` contains the runtime, the reference equations, fit drivers and verification scripts.
- `code/analysis/` contains the benchmark, weight export and diagnostic scripts.
- `analysis/force/` holds benchmark tables, current force checkpoints and figures. `analysis/pressure/` holds retained pressure research.
- `analysis/moments/` holds the moment benchmarks and performance figure.
- `high_level_params/` and `low_level_params_MZ/` hold reference vectors and aligning-moment sweep coefficients.

## Development

Install the fitting dependencies with `python -m pip install -r code/requirements.txt`.
Run `python tire_predict.py` and `python audit_literals.py` from `code/` to
check the embedded kernels and reference fit settings. The legacy baseline
fit runs from `code/` with `python run_baseline.py` and expects the TTC
cornering and straight-line inputs under `code/data/`. The R20 force and pressure
analysis scripts accept the TTC directory via `--data-dir`. In this workspace,
the raw inputs are available under `../tire_model_old/data`.

Run `python code/analysis/export_r20_force_weights.py` from the root to rebuild
the runtime archive from the selected checkpoints. For a distributable ZIP,
run `python export_bundle.py` from `code/`. See the fitting notes for
the data layout and diagnostic conventions. [Fitting notes](code/DECISIONS.md)
