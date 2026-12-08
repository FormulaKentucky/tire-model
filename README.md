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

An explicit geometry selects the hierarchy by default. Compare it with
`model="pooled"` to see the effect of geometry transfer. Both 16-inch setups
have lateral calibration only among the force families. The shipped force
models are pressure-blind. Overturning moment has its own measured calibration
and optional pressure term.

- API examples, units, model selectors and export instructions. [Usage guide](code/USAGE.md)
- Measured accuracy, geometry holdouts, pressure experiments and figures. [Current model report](analysis/MODEL_STATUS.md)

## Repository layout

- `code/` contains the runtime, the reference equations, fit drivers and verification scripts.
- `code/analysis/` contains the benchmark, weight export and diagnostic scripts.
- `analysis/force/` holds benchmark tables, current force checkpoints and figures. `analysis/pressure/` holds retained pressure research.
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
