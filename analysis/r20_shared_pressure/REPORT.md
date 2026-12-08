# R20 Pressure Correction With Shared Pacejka Parameters

The earlier pressure-stratified benchmark allowed a separate latent Pacejka coefficient vector in each pressure band. Even its shrinkage variant allowed those vectors to differ. That benchmark measured the gain from fitting separate curves. Its error reduction includes the added flexibility of refitting model shape and cannot be attributed to pressure alone. The earlier continuous-pressure models also made selected latent parameters functions of pressure.

This rerun uses a single pressure-independent Pacejka vector for each tire-and-rim specimen and force family. It fits pressure as an operating correction outside that vector.

## Model and validation

For pure slip, the correction scales the slip input and the force output of the existing Pacejka equation. The force and slip multipliers are positive and depend on pressure and a pressure-by-load term. At the nominal 82.7 kPa, the multipliers equal one. For combined slip, the corresponding corrected pure-slip force feeds the existing correction formula, and pressure can rescale the cross-slip input. This preserves the pure-slip limit. One correction is fitted per force family and shared across the training specimens. Each specimen’s latent vector is common to all its pressure bands.

- **Pressure blind:** one latent vector per specimen or one pooled vector per family for an unseen geometry.
- **Frozen latent vector with external pressure:** uses exactly the pressure-blind vectors and fits only the external pressure multipliers.
- **Joint shared vector with external pressure:** alternates between fitting one vector across all pressures and fitting the external response. There is still just one vector per specimen and family.

All three are NLLS fits. Complete sweeps are assigned to nominal 8, 10, 12, or 14 psi groups by median pressure. Three folds withhold complete sweeps and fit on the rest of the specimen. A second test withholds an entire pressure band. Geometry holdouts use only training geometries and a single pooled latent vector per force family, to test pressure correction without a neural geometry model. All methods within each protocol score identical rows.

## Held-out results

| Evaluation | Pressure blind | Frozen latent + pressure | Joint shared latent + pressure |
|---|---:|---:|---:|
| Complete sweeps omitted | 6.282% | 5.757% | 5.638% |
| Pressure band omitted | 6.666% | 6.304% | 6.019% |
| Rim configuration omitted | 7.586% | 7.184% | 7.071% |
| Whole tire size omitted | 8.861% | 8.555% | 8.443% |
| All measured rows fitted | 6.198% | 5.651% | 5.503% |

| Held-out sweep RMSE | Pressure blind | Frozen latent + pressure | Joint shared latent + pressure |
|---|---:|---:|---:|
| Lateral | 95.7 N | 84.5 N | 83.3 N |
| Longitudinal | 185.3 N | 154.4 N | 150.6 N |
| Combined Fx | 179.7 N | 169.6 N | 166.8 N |
| Combined Fy | 151.2 N | 149.3 N | 146.5 N |

With the coefficients frozen, error fell in all four families on held-out sweeps, and the aggregate fell by 8.4% relative. The largest gain was longitudinal. Joint calibration reduced the aggregate another 0.119 percentage points while maintaining one latent vector across all pressures. Combined Fy was essentially unchanged on unseen sizes. These results demonstrate a pressure effect without independent pressure-band coefficients. The earlier 64.8 N lateral score came from the separate-band fits and is not an estimate of what the pressure correction alone can achieve.

Normalized RMSE uses the 95th-percentile absolute force in each specimen-and-pressure-band case. The overall score averages within each family and then weights the four families equally. The whole-size and rim results evaluate a pooled non-neural control. They are not a rerun of the pressure-conditioned PINN, whose latent coefficients vary with pressure.

## Errors by tire and nominal pressure

Each panel shows held-out sweep RMSE in newtons at the four nominal pressure bands. The sweep count under each band is shared by the three fits. Only configurations with measurements for that force channel are shown.

[Lateral](pressure_error_lateral.png) · [Longitudinal](pressure_error_longitudinal.png) · [Combined Fx](pressure_error_combined_fx.png) · [Combined Fy](pressure_error_combined_fy.png)

## Reproduce

The archive has one `parameters` vector and one `fz0` per specimen and family for each model. Pressure response coefficients are stored separately, once per force family. The frozen-latent checkpoint uses the same parameter arrays and reference loads as the blind checkpoint.

[Shared NLLS controls](shared_controls.npz) · [Sweep holdouts](holdout_sweep.csv) · [Omitted pressure bands](holdout_pressure.csv) · [Whole-size holdouts](holdout_size.csv) · [Rim holdouts](holdout_configuration.csv) · [Fit-set scores](all_fit.csv)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for protocol in holdout_sweep holdout_pressure holdout_size holdout_configuration all_fit; do
    python code/analysis/r20_shared_pressure.py \
      --data-dir ../tire_model_old/data --protocol "$protocol"
done
```
