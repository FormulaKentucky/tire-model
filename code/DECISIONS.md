# Fitting and verification notes

## Reference pipeline

Run `python run_baseline.py` from `code/` with the TTC Round 9
`.mat` files in `data/cornering_SI/` and `data/straight_SI/`. The driver writes
per-spec vectors and diagnostics under `outputs/specs/`, plus consolidated
tables under `outputs/`. Use `python run_baseline.py --assemble-only` when the
per-spec results already exist. Keep the exact SciPy pin in `requirements.txt`
for reproducible solver behavior.

Keep reference fits aligned with the segmentation and masks in
`fit_pipeline.py`, including the exact-zero slip-ratio gate where used for
pure lateral slip. The numerical reference for the kernels is `magic.py`.
Use positive compressive loads in newtons, angles in degrees and dimensionless
slip ratios. Preserve coefficient order when handing vectors to the kernels.
Run `python tire_predict.py` for kernel parity and `python audit_literals.py`
after changing reference fit settings.

## R20 force models

Direct NLLS refits provide the force-space calibration control. Keep each
combined-force correction paired with the pure-slip inputs from the same
selected model. The hierarchy trains geometry-conditioned tire-level
coefficients and sweep-level corrections against direct force and NLLS
targets. Evaluate transfer by withholding an entire tire size or a full
configuration, including every associated sweep. Fit-set accuracy is useful
for checking calibration quality on measured setups.

The current model report records the force weight selection, validation
protocols and pressure experiments. [Model status](../analysis/MODEL_STATUS.md)

## Moment calibration

The Mx and Mz calibrations have their own fit and verification paths. Mx
has an optional pressure term. For Mz, preserve the first-pass matrix
shape `(9, n_segments)` and coefficient order used by `fit_pipeline.py`.
Check `verify_mx.py` after Mx changes and `verify_mz.py` after Mz changes.
Both scripts require TTC input data and the fitted vectors in `outputs/specs/`.
The Mz check also reads the first- and second-pass Parquet tables.
