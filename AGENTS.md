# Repository Guidelines

## Project Structure

- `code/tire_predict.py` provides the standalone NumPy API for Pacejka force and moment predictions. `code/magic.py` contains the reference equations, and `code/fit_pipeline.py` defines tire specs and fitting routines.
- `code/analysis/` contains diagnostic and holdout scripts. The numerical verification scripts live directly in `code/`. See `README.md` for model usage and `code/DECISIONS.md` for fitting rationale.
- `high_level_params/` contains fitted CSV tables and NumPy vectors. `low_level_params_MZ/` contains per-segment aligning-moment coefficients. `pinn/` contains neural predictions and weights, and `figures/` contains diagnostic plots.

## Development Commands

From the repository root, install the fitting dependencies in a Python virtual environment with `python -m pip install -r code/requirements.txt`. Keep the exact SciPy pin because solver defaults affect fit reproducibility. The standalone prediction API needs only NumPy.

Run the following scripts from `code/` so their relative paths resolve:

- `python run_baseline.py` fits the configured specs and assembles Parquet results under `outputs/`. Refitting requires Calspan TTC Round 9 `.mat` files under `data/cornering_SI/` and `data/straight_SI/`.
- `python run_baseline.py --assemble-only` rebuilds the tables from existing per-spec results.

## Coding Style and Naming

Use four-space indentation, `snake_case` for Python functions, and uppercase constants. Preserve established tire IDs such as `lat_180X60_R20_70` and coefficient order. Keep MZ segment matrices in `(9, n_segments)` layout. Preserve API units and signs, including positive compressive `F_z`, angles in degrees, and dimensionless slip ratios.

## Testing

Run `python tire_predict.py` for predictor parity with `magic.py` and `python audit_literals.py` after editing reference fit settings. Run `python verify_mx.py` for overturning-moment changes and `python verify_mz.py` for aligning-moment changes. Both moment checks need TTC inputs and vectors under `outputs/specs/`. The MZ check also reads `outputs/mz_first_pass.parquet` and `outputs/mz_second_pass.parquet`. Use the scripts’ numerical tolerances as acceptance criteria.

## Commits and Pull Requests

This snapshot has no accessible commit history. Use short, descriptive commit subjects. In PRs, summarize the affected model families, list verification commands and results, identify regenerated artifacts, and link the related issue when available. Include updated plots when they show a change in fit quality.
