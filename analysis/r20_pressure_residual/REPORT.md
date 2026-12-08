# Analytical Pressure Residual Correction for R20

A pressure correction can be estimated directly from the signed force residual of a frozen NLLS Pacejka model. No neural network was trained, and the latent vectors were independent of pressure. A polynomial of pressure alone explained little. A pressure-dependent correction scaled by the original force curve transferred to unseen R20 sizes, with the clearest improvement in pure longitudinal force.

The **linear operating correction** was the safer choice when both a tire size and a pressure band were missing from training. The **quadratic operating correction** was useful when the pressure range was represented in the training data. This difference matters more than the small gain from geometry weighting.

## Analytical model

Let `F0` be the frozen model prediction, `e = Fmeasured − F0`, `q = (P_kPa − 82.7) / 25`, and `L = tanh((Fz/Fz0 − 1) / 0.65)`. The training target is the signed residual. RMSE can form a bowl even when force errors change sign across a sweep. A bowl in RMSE therefore does not imply that the signed correction should be quadratic.

The pure-slip linear law is

```text
Fcorrected = F0 + q × (a × F0 + b × T + c × F0 × L)
T = Fz × u / (1 + u²)
u = tan(slip angle) / 0.08 for lateral, or slip ratio / 0.08 for longitudinal
```

The second feature, `T`, is signed and emphasizes the force response near the center of the sweep. The quadratic version adds a second set of coefficients on the same features multiplied by `q²`. The pressure-only comparison instead uses `Fz0 × (a q + b q²)`. That comparison is a diagnostic, since a constant signed force offset across a sweep can distort small-slip behavior.

For combined slip, the corrected pure-slip force is propagated through the fixed Pacejka reduction factor first. The remaining signed residual is fitted using the baseline combined-to-pure force difference and a signed cross-slip feature that vanishes at zero cross-slip. The linear and quadratic forms both recover the corrected pure-slip limit. Every pressure correction vanishes at 82.7 kPa.

The coefficients are obtained by weighted linear least squares with ridge penalties. Each training configuration has equal influence after its force reference and sample count are accounted for. The geometry-weighted version blends the residual fit statistics from training configurations using their similarity in the four existing dimensions. The specimen-weighted version gives more weight to the matching specimen when available. There is no optimization of the latent Pacejka parameters during residual fitting.

For example, the fitted shared linear pure-slip coefficients from the frozen geometry baseline are as follows.

| Force family | `a` on baseline force | `b` on near-center feature | `c` on load interaction |
|---|---:|---:|---:|
| Lateral | −0.06572 | +0.10833 | +0.05051 |
| Longitudinal | −0.09360 | −0.07812 | +0.02349 |

[All fitted coefficients by specimen](residual_coefficients.csv) · [Illustrative correction curves](analytical_pressure_curves.png) · [Numerical curves, all four channels](measured_pressure_curves.csv)

## Holdout results

The baseline is fitted using only the training side of each fold, then frozen before fitting the residual law. For known specimens it is a per-specimen NLLS fit. For unknown geometry, the primary comparison uses a deterministic mixture of frozen Pacejka donor curves and a pooled curve. The donor contribution decreases with geometry distance and is capped at one-half. A separate set of results uses the pooled baseline alone. The same test rows and force normalizers are used for every model within each protocol.

| Evaluation | Frozen baseline | Pressure-only polynomial | Linear operating law | Geometry-weighted quadratic |
|---|---:|---:|---:|---:|
| Whole sweeps omitted on measured specimens | 6.282% | 6.123% | 5.761% | **5.621%** |
| Whole pressure band omitted | 6.666% | 6.659% | **6.297%** | 6.815% |
| New rim configuration | 7.339% | 7.225% | 6.936% | **6.700%** |
| New tire size | 8.750% | 8.687% | 8.481% | **8.381%** |
| New tire size and pressure band omitted together | 9.094% | 9.193% | **8.809%** | 9.293% |

Scores are mean normalized force RMSE, with equal weight for lateral, longitudinal, combined Fx and combined Fy. The full CSVs include the unweighted quadratic and specimen-weighted variants. The latter was 8.371% in the whole-size holdout, effectively tied with the geometry-weighted quadratic.

The shared linear correction reduced pure longitudinal RMSE from **194.2 to 166.4 N** for unseen sizes and from **209.7 to 181.2 N** when both size and pressure band were omitted. Lateral improved from 213.9 to 209.5 N in the latter test, while combined Fy was essentially unchanged at 269.9 versus 269.7 N. For the new-rim holdout, the geometry-weighted quadratic lowered lateral from 155.4 to 143.8 N and combined Fy from 189.8 to 180.2 N. Keeping the linear correction is preferable when extrapolating in pressure. The quadratic form can overcorrect at an omitted pressure extreme.

The pressure-only result and the remaining errors in the stronger models give little support to treating all remaining error as pressure. Pressure was predictive after conditioning on operating point. The tests do not separate pressure from every correlated test condition. Only the two larger sizes have straight-line or combined-slip data, and the 16-inch straight-line estimates remain unvalidated.

[Holdout comparison figure](pressure_residual_transfer.png) · [Sweep holdouts](holdout_sweep.csv) · [Omitted pressure](holdout_pressure.csv) · [New rim](holdout_configuration_geometry.csv) · [New size](holdout_size_geometry.csv) · [New size and pressure](holdout_size_pressure_geometry.csv) · [Pooled-only whole-size control](holdout_size.csv)

## Use and reproduce

The [geometry calibration](geometry_residual_models.npz) contains the frozen pooled and donor curves and the fitted residual laws. The [measured-specimen calibration](measured_residual_models.npz) contains the individual latent vectors. This is an opt-in analysis model. The recommended first estimate for simultaneous geometry and pressure extrapolation is the shared linear law.

```python
from r20_pressure_residual import load_calibration, predict_conditions

model = load_calibration("analysis/r20_pressure_residual/geometry_residual_models.npz")
geometry = (16.0, 7.5, 10.0, 7.0)
fx = predict_conditions(model, "longitudinal", geometry, 900,
                        pressure_kpa=[55, 69, 82.7, 96], slip_ratio=0.08)
```

Run the example from the repository root with `code` and `code/analysis` on `PYTHONPATH`. Geometry order is overall tire diameter, section width, rim diameter and rim width in inches. Run these commands with the existing fitting dependencies and TTC data to reproduce:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for protocol in all_fit holdout_sweep holdout_pressure holdout_configuration holdout_size holdout_size_pressure; do
    python code/analysis/r20_pressure_residual.py \
      --data-dir ../tire_model_old/data --protocol "$protocol"
done
for protocol in pooled_fit holdout_configuration holdout_size holdout_size_pressure; do
    python code/analysis/r20_pressure_residual.py \
      --data-dir ../tire_model_old/data --protocol "$protocol" --geometry-baseline
done
python code/analysis/plot_r20_pressure_residual.py
```
