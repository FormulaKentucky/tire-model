# Tire model — usage

Pacejka tire prediction from Calspan TTC Round 9 fits. The runtime uses only NumPy.

```python
import tire_predict as tp

tp.available_tires()
# ['16.0X7.5-10 R20 7.0', '16.0X7.5-10 R20 8.0', '18.0X6.0-10 R20 6.0',
#  '18.0X6.0-10 R20 7.0', '20.5X7.0-13 R20 7.0', '20.5X7.0-13 R20 8.0']

# pure lateral slip
F_y = tp.lateral_force(F_z=800, slip_angle_deg=5, camber_deg=0,
                       tire="16.0X7.5-10 R20 7.0")          # 1765 N

# pure longitudinal slip
F_x = tp.longitudinal_force(F_z=800, slip_ratio=0.1,
                            tire="20.5X7.0-13 R20 7.0")

# combined slip (applies the G corrections)
F_x, F_y = tp.combined_force(F_z=800, slip_angle_deg=3, slip_ratio=0.1,
                             camber_deg=0, tire="18.0X6.0-10 R20 6.0")

# overturning moment (pure slip — takes no slip ratio)
M_x = tp.overturning_moment(F_z=800, slip_angle_deg=5, camber_deg=2,
                            tire="20.5X7.0-13 R20 7.0")      # 11.9 N·m

# ...and with inflation pressure, which matters a lot for M_x
M_x = tp.overturning_moment(F_z=800, slip_angle_deg=5, camber_deg=2,
                            tire="20.5X7.0-13 R20 7.0",
                            pressure_kpa=55)                 # 18.3 N·m at 8 psi

# raw parameters, e.g. to hand to another tool
tp.get_params("16.0X7.5-10 R20 7.0", family="lateral")
tp.get_params("16.0X7.5-10 R20 7.0", family="mx")
```

All inputs accept numpy arrays, so you can vectorise over a whole lap.

`overturning_moment` is available for **all six tires**, including the two
16.0X7.5-10 specs that have no combined-slip data.

## Choose a force weight set

Use `model=` to select a specific weight set. A `tire=` value can be a
known display name or its specimen ID. For an arbitrary geometry, pass
`geometry=(overall_diameter, section_width, rim_diameter, rim_width)`
in inches. Geometry alone selects `"hierarchical"`.

| `model` | Use |
|---|---|
| `"nlls"` | Direct force-space NLLS refit for a configuration and force family with measurements. Use it for a measured setup or as a calibration reference. |
| `"hierarchical"` | First geometry estimate for an unmeasured R20 setup. Uses the fixed four-dimension kernel, shared sweep-level coefficients, and 4.5% Huber training. |
| `"pooled"` | Regularized pooled NLLS baseline. Use it to assess how much the geometry transfer changes the force. Geometry is optional and has no effect on force. |
| `"rbf"` | Regularized tire-level RBF model trained with NLLS force targets. Useful for comparing geometry transfer before the sweep-level refinement. |
| `"hierarchical_l2"` | Squared-loss hierarchy for comparison, particularly when combined Fx is the priority. |
| `"whole_size_candidate"` | Geometry-conditioned sweep with 1.25% Huber. Use as an exploratory comparison when the entire size was unmeasured. |
| `"rim_candidate"` | Geometry-conditioned sweep with 14% Huber. Use as an exploratory comparison for a new rim width on a measured size. |

```python
tp.force_model_catalog()
tp.force_model_coverage("160X75_R20_70")  # lateral measured, straight-line and combined slip extrapolated

fy = tp.lateral_force(900, 4, tire="160X75_R20_70", model="nlls")
geometry = (19.0, 6.5, 10.0, 7.0)
fx, fy = tp.combined_force(900, 4, 0.08, geometry=geometry)
fx_pool, fy_pool = tp.combined_force(900, 4, 0.08, model="pooled")
px = tp.get_params(family="longitudinal", geometry=geometry, model="hierarchical")
```

`force_model_coverage` reports the nearest measured dimensions and their
distance in scaled geometry units for each force family. Use that distance
to compare coverage. It has no validated accuracy threshold. A direct NLLS
request for an unavailable force family raises. The hierarchical combined
call uses the selected model’s own pure-slip inputs for both channels.
`get_params` exposes the tire-level P or R vector. The hierarchy also uses
operating-point corrections to its sweep-level terms at inference.

## Predict moments with the force hierarchy

Pass `model="hierarchical"` for a named tire or pass explicit geometry in
inches. The Mx head predicts QSX terms and uses the force hierarchy's Fy.
The independently trained Mz head uses Pacejka's trail, residual torque and
longitudinal-force arm equations. The trail uses Fy with the slip-induced
lateral shift subtracted.

```python
geometry = (19.0, 6.5, 10.0, 7.0)
mx = tp.overturning_moment(900, 4, geometry=geometry, slip_ratio=0.08)
mz = tp.aligning_moment(900, 4, 0.08, geometry=geometry)
mz_pure = tp.aligning_moment(900, 4, tire="16.0X7.5-10 R20 7.0",
                             model="hierarchical")
```

Use `model="pooled"` to run the shared least-squares moment base with the
same hierarchical force carriers. For measured Mz choose `model="nlls"`.
For Mx, choose `model="pacejka"` to try equations (4.122–124) or
`model="pacejka_camber"` for the linear camber extension. Both families
return newton-metres. The 16-inch setups have cornering
measurements. Their straight-line moment predictions are extrapolations.
The new Mx head is pressure-blind. The embedded Mx calibration accepts
`pressure_kpa` for a measured configuration. Keep `r20_moments.py` and
`r20_moment_weights.npz` beside the force runtime files.
[Moment benchmarks](../analysis/moments/REPORT.md)

### Existing calls and analysis weights

Existing calls with only a named tire use the embedded calibration.
`source="pinn"` selects the original archived MLP fallback for an unavailable
family. `source="pooled"` selects the old embedded fallback. Both legacy
options prefer measured fits. The named `model="pooled"` selects the newer
regularized pooled control directly. Use one selector per call. Named-tire
Mx calls use the embedded calibration by default. Mz calls use the corrected
head by default and expose the embedded calibration through `model="legacy"`.

The force API ships the selected pressure-blind weights. The optional pressure
term for overturning moment belongs to its separate calibration. See the
holdout results and weight choices in the [current model report](../analysis/MODEL_STATUS.md).

### Runtime files

Keep `tire_predict.py`, `r20_runtime.py`, `r20_geometry.py`,
`r20_hierarchical.py`, and `r20_force_weights.npz` together for named models.
They are included by `export_bundle.py`. Embedded calibration calls also run
with `tire_predict.py` alone.

Regenerate the runtime weight archive from the selected repository
checkpoints with `python code/analysis/export_r20_force_weights.py`.
The catalog records the source artifact for each named set.

## Units and signs

| | |
|---|---|
| `F_z` | newtons, **positive in compression** — pass load as a positive number |
| `slip_angle_deg`, `camber_deg` | degrees |
| `slip_ratio` | dimensionless |
| returns | newtons, following `magic.py`'s conventions |

## Original embedded calibration accuracy

RMSE as a percentage of 95th-percentile force, measured on the data each tire
was fitted to:

| family | range | verdict |
|---|---|---|
| lateral | 3.2 – 4.7% | usable |
| longitudinal | 6.1 – 7.9% | usable |
| G_x (combined) | 8.2 – 8.8% | usable |
| G_y (combined) | 10.0 – 18.3% | weakest |

`M_x` is scored differently, and better: **held-out** error, GroupKFold by
segment, so it is not measured on the data it was fitted to. The force
families above are in-sample fit quality and are not directly comparable.

| M_x | held-out, % of p95 abs M_x |
|---|---|
| without `pressure_kpa` | 10.1% mean (9.2 – 10.9) |
| with `pressure_kpa` | 8.2% mean (5.5 – 10.8) |

Inflation pressure matters more for `M_x` than tire size does. The
lateral-force coefficient falls about 35% from 8 to 14 psi, consistently in
every tire measured, so pass `pressure_kpa` if you know it. Omitting it gives
the model as `magic.py` defines it, valid near the ~83 kPa (12 psi) test
pressure.

Four tires have aligning-moment calibrations. Their predictive accuracy has limited validation. The TTC files carry no My channel.

Per tire, worst first:

| spec | family | % of peak |
|---|---|---|
| GY_180X60_R20_60 | gy | 18.3% |
| GY_180X60_R20_70 | gy | 11.1% |
| GY_205X70_R20_70 | gy | 10.3% |
| GY_205X70_R20_80 | gy | 10.0% |
| GX_180X60_R20_70 | gx | 8.8% |
| GX_180X60_R20_60 | gx | 8.6% |
| GX_205X70_R20_80 | gx | 8.3% |
| GX_205X70_R20_70 | gx | 8.2% |
| long_180X60_R20_60 | longitudinal | 7.9% |
| long_180X60_R20_70 | longitudinal | 7.0% |
| long_205X70_R20_70 | longitudinal | 6.2% |
| long_205X70_R20_80 | longitudinal | 6.1% |
| lat_180X60_R20_60 | lateral | 4.7% |
| lat_160X75_R20_80 | lateral | 4.5% |
| lat_160X75_R20_70 | lateral | 4.5% |
| lat_205X70_R20_70 | lateral | 4.1% |
| lat_180X60_R20_70 | lateral | 3.8% |
| lat_205X70_R20_80 | lateral | 3.2% |

## Measurement coverage

The straight-line and combined-slip fits cover the two 18-inch and the two
20.5-inch configurations. Both 16-inch setups have measured lateral fits.
Their other forces can be estimated through an explicit geometry model.

The 18.0×6.0–10 tire on the 6-inch rim had a narrow combined lateral angle
sweep. Its embedded calibration emits a warning when that G_y fit is used.
The force models describe steady-state behavior. Use the whole-size holdout
results for an unseen size and the rim holdouts for a new width on a measured
size.

## Files

| file | contents |
|---|---|
| `tire_predict.py` | main API and embedded calibration |
| `r20_force_weights.npz` | selected named weights for R20 forces |
| `outputs/tire_parameters.csv` | per-tire parameters, wide format |
| `outputs/pooled_fallback.csv` | pooled fallback parameters |
| `outputs/baseline_params.parquet` | same, long format |
| `outputs/baseline_diagnostics.parquet` | fit diagnostics per spec |

## Verification

```
python tire_predict.py
```

Checks the embedded force functions reproduce `magic.py` exactly. Currently
`0.000e+00` relative difference. Run it after any change.

```
python verify_mx.py
```

The equivalent gate for `M_x`. `run_mx` solves a linear system instead of
iterating on `magic.fit_MX`, because that residual is linear in its three
parameters. This proves the substitution is sound, per tire: `magic.fit_MX`'s
own residual at the solution matches the linear system (~1e-14), and driving
`least_squares` on `magic.fit_MX` from a neutral seed lands on the same
parameters (~1e-13). All 6 tires pass.

Supersedes `tire_model.py`, whose parameters are the stale 20-parameter form.
