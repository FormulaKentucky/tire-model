# R20 Pacejka Force Benchmark and Geometry Transfer

The archived PINN beats the shipped NLLS vectors on both combined-slip force channels when they use identical pure-slip inputs. Refitting NLLS against the measured forces closes that gap on every measured configuration. For geometry transfer, regularizing the pooled Pacejka fit matters much more than matching the per-tire NLLS curves, particularly when both rim widths of a tire size are held out.

## Repository state and data

- `magic.py` implements the reference equations. `fit_pipeline.py` applies the original TTC sweep selection and runs the two-pass NLLS calibration. The high-level legacy residual fits first-pass shape coefficients. The standalone `tire_predict.py` evaluates the resulting Pacejka forces and uses measured parameters for known specs.
- `pinn/pinn_weights.npz` carries longitudinal, Gx and Gy weights. Direct NumPy inference reproduces the two saved 16-inch predictions for each family within a relative and absolute tolerance of 1e-12. This checkout lacks the legacy trainer's `dataset` and `train` modules. It also has no lateral checkpoint. The new training and inference code runs independently of the old trainer.
- The Round 9 files came from `../tire_model_old/data`. The measured sets cover six lateral configurations across 16.0×7.5, 18.0×6.0, and 20.5×7.0, and four straight-line configurations across the two larger sizes. The benchmark keeps the repository's segmentation and straight-line zero-slip dropout filter. It converts TTC `FZ` and `FY` signs to the Pacejka convention, uses positive compressive load and scores on measured forces in newtons. Gx and Gy use the deployed correction cap at 1.

## Measured force benchmark

Mean of per-configuration force RMSE, in N. Each checkpoint and shipped NLLS pair uses the same accepted rows. These are **fit-set scores**. The checkpoint was trained on the measured straight-line configurations.

| Family | Configs | Shipped NLLS | Archived PINN | Matched direct NLLS | Refitted pure-slip input and G head |
|---|---:|---:|---:|---:|---:|
| Lateral | 6 | 96.3 | — | 83.8 | — |
| Longitudinal | 4 | 182.8 | 180.9 | 175.3 | — |
| Combined Fx (Gx) | 4 | 218.2 | 142.0 | 141.1 | 142.2 |
| Combined Fy (Gy) | 4 | 239.8 | 146.3 | 124.9 | 123.4 |

For the combined-slip checkpoint comparison, the matched direct NLLS column uses the same shipped pure-slip curves as the archive. A second control refits each pure-slip curve, then refits its combined correction with that new curve. The separate controls reflect how a G head and its pure-slip input interact. End-to-end archived Gx, using the archived longitudinal head as well, gives 148.3 N mean RMSE. Archived Gy uses the shipped lateral fit because the archive has no lateral head.

The direct fits optimize the deployed equations against force. The per-tire controls use six deterministic starts, rank candidates on the full accepted data, and polish the two best. Capped fits and G heads whose pure-slip inputs changed get a full-row Levenberg–Marquardt continuation. The matched combined-slip refits use three starts, including the archived checkpoint. This is the best fit found in the stated search, with pressure, temperature, speed and transients outside the model. Solver stopping status and start-to-finish errors are retained in `nlls_diagnostics.json`. The error differences reflect both the change in objective and optimization. The per-tire refits are calibration references, and fit-set RMSE does not estimate their performance on new runs.

[Measured force benchmark](measured_benchmark.png) · [Representative sweeps](force_sweeps.png)

## Geometry holdouts

The geometry model uses diameter, section width, rim diameter and rim width in inches. A small Gaussian radial basis function network predicts a bounded adjustment to the pooled Pacejka coefficients. One variant trains on measured force. The distilled variant uses 75% NLLS force and 25% measured force as the target, with a penalty on the output weights. Force-space matching avoids forcing the network to reproduce individual coefficients that can trade off against one another. The prior variant additionally shrinks the pooled coefficients toward fixed engineering seeds using family-specific coefficient scales.

Each fold trains the pooled and neural models using only its training configurations. Gx and Gy use pure-slip curves predicted by the corresponding model. The NLLS fit from the omitted configuration is used only to report agreement on that configuration. Reference loads for inference come from training runs.

Both tables report mean per-configuration RMSE in N.

### One rim configuration omitted

| Family | Pooled | Distilled | Pooled with prior | Force-only with prior | Distilled with prior |
|---|---:|---:|---:|---:|---:|
| Lateral | 149.6 | 117.2 | 160.0 | 113.7 | 113.8 |
| Longitudinal | 190.1 | 189.3 | 190.4 | 189.1 | 188.7 |
| Combined Fx (Gx) | 156.4 | 160.4 | 174.7 | 175.0 | 175.2 |
| Combined Fy (Gy) | 165.1 | 137.2 | 195.4 | 161.6 | 161.8 |

### Both configurations of a tire size omitted

| Family | Pooled | Distilled | Pooled with prior | Force-only with prior | Distilled with prior |
|---|---:|---:|---:|---:|---:|
| Lateral | 267.6 | 261.0 | 206.4 | 198.1 | 198.3 |
| Longitudinal | 420.3 | 425.8 | 194.8 | 193.7 | 193.9 |
| Combined Fx (Gx) | 508.1 | 518.5 | 178.9 | 178.8 | 178.9 |
| Combined Fy (Gy) | 289.1 | 279.9 | 267.7 | 253.6 | 253.1 |

[Whole-size holdout](size_holdout.png) · [Rim-configuration holdout](configuration_holdout.png)

With a whole size omitted, the prior reduced distilled model RMSE by 24% for lateral, 54% for longitudinal, 66% for Gx, and 10% for Gy. Comparing the two prior-trained models shows how little the 75% teacher target changed test accuracy. The geometry correction helped lateral and Gy relative to the prior-trained pooled control. Longitudinal and Gx were effectively tied with that control. The largest lateral whole-size RMSE was 357 N.

With all data included, the regularized, distilled network's mean force discrepancy to the per-tire NLLS control was 35 N lateral, 41 N longitudinal, 87 N Gx and 65 N Gy. These discrepancies measure fit-set fidelity. The two straight-line sizes leave just one size to learn from in each whole-size fold. Diameter, section width and rim diameter vary together across those sizes, so the results cannot isolate their individual effects. Inflation pressure also varies within specs.

## Using the model

The [NumPy geometry API](../../code/r20_geometry.py) loads the regularized, distilled model by default. Run from `code/` or add it to `PYTHONPATH`. Geometry order is overall diameter, section width, rim diameter and rim width, all in inches.

```python
from r20_geometry import R20GeometryModel

model = R20GeometryModel()
geometry = (16.0, 7.5, 10.0, 7.0)
fx = model.predict("longitudinal", geometry, 900, slip_ratio=0.08)
fy_combined = model.predict(
    "gy", geometry, 900, slip_angle_deg=4, camber_deg=1, slip_ratio=0.08
)
```

Set `pooled=True` to query the pooled control on the same inputs. `support_distance` measures the distance to the closest measured configuration for that force family in kernel-scaled geometry units. It is a coverage diagnostic. For the 16.0×7.5 tire, lateral is measured on both rims. Longitudinal, Gx and Gy are extrapolations from 18.0 and 20.5-inch tires. The [16-inch force curves](16_inch_predictions.png) and prediction vectors in `unmeasured_160x75.npz` are research estimates. Load and slip sweeps can check their numerical behavior. Validating them requires straight-line and combined-slip TTC measurements on both 16-inch rims.

## Reproduce

From the repository root with the existing fitting dependencies installed:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/analysis/r20_benchmark.py \
  --data-dir ../tire_model_old/data --workers 8
python code/analysis/plot_r20_benchmark.py --data-dir ../tire_model_old/data
```

See [per-configuration accuracy](accuracy.csv), [prior experiment](regularized_accuracy.csv) and [same-input G refits](archive_polish.csv). `teacher_rmse_n` is the model-to-NLLS force discrepancy on the same samples. `nrmse_pct` is force RMSE as a percentage of that spec's 95th percentile absolute measured force. The original predictor parity check passes with zero relative difference and the literal audit matches all 18 reference blocks.
