# Pressure-Aware R20 Pacejka PINN

**Parameter-sharing correction.** The PINN in this report varies the tire-level Pacejka vector with pressure. The follow-up evaluates a model with shared, pressure-independent latent coefficients and an external pressure correction. [Shared-parameter rerun](../r20_shared_pressure/REPORT.md)

Inflation pressure improved transfer most clearly for longitudinal and combined longitudinal force. A compact pressure response also gave the best overall result on unseen tire sizes and pressure bands among the learned-weight models. The compact model is available as an opt-in predictor. Learning a separate pressure weight per force family made little difference relative to fixing the weight at one.

## Model

The pressure extension conditions the existing hierarchical PINN on geometry **and measured inflation pressure**. The Pacejka force equations use the resulting coefficients. The reference force equations in `magic.py` and the measured-fit API in `tire_predict.py` remain the calibration reference.

The pressure coordinate is `z = tanh(w * (P_kPa - 82.7) / 25)`. The positive learned weight `w` is bounded between 0.5 and 2, with a penalty toward 1. It scales the pressure input before saturation. The fitted coefficient slopes determine the sign and amplitude of the force change. At 82.7 kPa, the explicit pressure correction is zero.

- The **tire-level head** predicts the nominal P or R coefficients from the same four geometry dimensions, then adds pressure-dependent changes to those coefficients. The flexible version uses linear and quadratic terms in `z`. An optional interaction lets these slopes vary by geometry with bounded RBF adjustments.
- The **sweep-level head** applies its existing corrections to the implied BCDE or BCES terms. It also sees `z` and a pressure-by-load term. The flexible version includes `z²`.
- The **compact version** restricts tire-level pressure changes to selected friction and stiffness coefficients for pure slip and selected reduction and offset coefficients for combined slip. It uses a linear pressure term at the tire level, plus pressure and pressure-by-load at the sweep level. The pressure slopes are shared across geometries. Geometry still governs the nominal coefficient vector.

Both levels are trained against measured force with the established 4.5% Huber cutoff and the existing first-pass coefficient supervision. Combined Fx and Fy use pure-slip curves evaluated at the same pressure. The exported compact weights were 1.043 lateral, 0.934 longitudinal, 0.993 Gx, and 1.067 Gy. Their closeness to one and the fixed-weight comparison support interpreting them as input scalings.

## Pressure coverage and validation

The TTC `P` channel is read in kPa. The data loader excludes nonfinite readings and readings at or below 1 kPa, consistent with the repository’s existing pressure gate. Every previously accepted force row in these data passed the pressure gate. The methods therefore use identical rows. Measured pressures on those rows span **45.8–100.7 kPa**.

The geometry protocols omit a whole tire size or one rim configuration. The additional pressure protocol omits one nominal band across the measured geometries at a time. It groups each complete sweep by its median pressure, assigning it to the 8, 10, 12, or 14 psi band. Actual readings within a sweep can drift. The 8 and 10 psi bands overlap slightly in their pointwise ranges. The pressure holdouts exclude the entire assigned sweep from the training controls, first-pass targets, and PINN fit. For these folds, the NLLS controls are refitted from the remaining rows so their coefficients do not carry information from the omitted band. Holding out 8 or 14 psi tests pressure extrapolation.

## Results

Mean normalized RMSE averages per-configuration RMSE relative to the 95th-percentile absolute measured force, with equal weight for the four force families. For the pressure-band protocol, each configuration and band is one scored case. Force RMSE below is the corresponding mean in newtons.

| Model | Whole size omitted | One rim configuration omitted | Pressure band omitted |
|---|---:|---:|---:|
| Pressure blind | 8.125% | 6.310% | 6.315% |
| Flexible pressure head, fixed weight | 7.805% | 5.712% | 6.058% |
| Flexible pressure head, learned weight | 7.816% | 5.713% | 6.097% |
| Flexible head with geometry-specific pressure slopes | 7.812% | **5.705%** | 6.101% |
| Compact head, fixed weight | **7.747%** | 5.763% | **5.337%** |
| Compact head, learned weight | 7.749% | 5.765% | 5.341% |

| Force channel | Whole size, blind → compact learned | Rim holdout, blind → compact learned | Pressure band, blind → compact learned |
|---|---:|---:|---:|
| Lateral | 199.0 → 195.1 N | 112.2 → 103.5 N | 104.3 → 87.7 N |
| Longitudinal | 191.1 → 166.5 N | 182.2 → 153.1 N | 201.2 → 150.6 N |
| Combined Fx | 170.9 → 160.4 N | 166.1 → 152.2 N | 166.3 → 145.6 N |
| Combined Fy | 237.6 → 237.0 N | 154.4 → 149.9 N | 142.1 → 134.3 N |

The compact learned-weight model lowered whole-size aggregate error by about **4.6% relative** and pressure-band error by **15.4% relative**. The flexible model was slightly better for a new rim width, but its longitudinal error rose to 218.0 N on omitted pressure bands. The compact response kept that error to 150.6 N. This supports using a limited pressure response for extrapolation. The improvement comes from adding pressure-conditioned coefficients. The learned weight alone had little incremental effect. The compact fixed-weight and learned-weight scores are effectively tied.

The 16-inch setups still have lateral measurements only. Their longitudinal and combined-slip predictions require extrapolation from the two larger sizes, even when pressure is supplied. Pressure response beyond the tested range and transfer to other compounds are outside the validation data.

[Matched holdout figure](pressure_holdouts.png) · [Illustrative lateral pressure curves](lateral_pressure_response.png) · [Pressure coverage](coverage.csv) · [Whole-size rows](holdout_size.csv) · [Rim-holdout rows](holdout_configuration.csv) · [Pressure-band rows](holdout_pressure.csv) · [Fit-set rows](all_fit.csv)

## Use the pressure-aware model

Run with `code/` on `PYTHONPATH`. Geometry is overall diameter, section width, rim diameter, and rim width in inches. Load is positive in newtons, pressure is in kPa, and angles are in degrees.

```python
from r20_hierarchical import R20HierarchicalModel

model = R20HierarchicalModel(pressure_aware=True)
geometry = (20.5, 7.0, 13.0, 7.0)

fy = model.predict("lateral", geometry, 900, slip_angle_deg=4,
                   pressure_kpa=[55, 69, 82.7, 96])
params, fz0 = model.parameters("lateral", geometry, pressure_kpa=69)
```

The compact model accepts scalar or broadcastable pressure arrays. Omitting pressure evaluates at 82.7 kPa. `coefficients()` exposes BCDE or BCES at a specified condition. The original `R20HierarchicalModel()` continues to load the pressure-blind checkpoint. The other pressure variants can be opened by passing their checkpoint path explicitly.

To reproduce from the repository root using the fitting dependencies and saved NLLS controls:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for protocol in holdout_size holdout_configuration holdout_pressure all_fit; do
    python code/analysis/r20_pressure.py \
      --data-dir ../tire_model_old/data --protocol "$protocol"
done
python code/analysis/plot_r20_pressure.py --model pressure_compact
```

The implementation was checked for nominal-pressure equivalence within the pressure-aware model, scalar and vector pressure parity, finite force over a load and pressure grid, preservation of both combined-to-pure force limits, and rejection of nonpositive or nonfinite pressure.
