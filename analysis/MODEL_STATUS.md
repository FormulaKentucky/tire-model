# R20 tire model status

Use the direct force-space NLLS calibration for a measured tire and force
family. For an unmeasured R20 setup, start with the 4.5% Huber hierarchy and
compare it with regularized pooled NLLS. That comparison shows how much
the geometry changes the estimate. Both 16.0×7.5–10 configurations have
measured lateral force. Their longitudinal and combined forces are extrapolations
from the 18.0×6.0–10 and 20.5×7.0–13 tire sizes.

## Weight sets in the runtime

| `model=` | Intended use |
|---|---|
| `nlls` | Fit to measured force for the specified tire and family. Also supplies the direct calibration control. |
| `hierarchical` | Default for an unseen geometry. Uses tire-level Pacejka vectors and learned sweep-level corrections with a 4.5% Huber cutoff. |
| `pooled` | Geometry-independent regularized NLLS reference. |
| `rbf` | Tire-level transfer trained with NLLS force targets, useful for isolating the contribution of the sweep hierarchy. |
| `hierarchical_l2` | Squared-loss comparison, with the lowest combined Fx error among the models below. |
| `whole_size_candidate` | Exploratory 1.25% Huber checkpoint selected on whole-size holdouts. |
| `rim_candidate` | Exploratory 14% Huber checkpoint selected on rim configuration holdouts. |

The hierarchy trains the geometry-conditioned Pacejka vectors together with
the sweep-level terms they produce. It uses measured force and NLLS targets
to keep the two levels consistent. The output is still evaluated through the
Pacejka force equations. Geometry is specified as overall diameter, section
width, rim diameter and rim width in inches. Use `force_model_catalog()` to
inspect weights and `force_model_coverage(geometry=...)` to check the nearest
calibrated geometry for each family. Coverage distance has no calibrated
error threshold. [API usage](../code/USAGE.md)

## Validation and metrics

RMSE is the root mean squared difference between predicted and measured
force, in newtons. For each specimen and family, nRMSE divides RMSE by the
95th percentile of absolute measured force. The aggregate averages specimens
within each family and then weights the four families equally. MAE is the
mean absolute error, bias is the mean signed prediction error and P95 absolute
error is the threshold below which 95% of absolute errors fall. Teacher RMSE
measures model disagreement with the direct NLLS force prediction.

Direct NLLS fit-set RMSE averages 83.8 N lateral, 175.3 N longitudinal,
142.2 N combined Fx and 123.4 N combined Fy. The size holdouts below exclude
all rims of one tire size at a time. There are three tested sizes for lateral
and two for longitudinal and combined slip. Configuration holdouts exclude
one tire and rim combination at a time. [Measured comparison](force/baseline/measured_benchmark.png) · [Force sweeps](force/baseline/force_sweeps.png)

| Whole-size holdout | Lateral (N) | Longitudinal (N) | Combined Fx (N) | Combined Fy (N) | Mean nRMSE |
|---|---:|---:|---:|---:|---:|
| Regularized pooled NLLS | 206.4 | 194.8 | 178.9 | 267.7 | 8.680% |
| Regularized distilled RBF | 198.3 | 193.9 | 178.9 | 253.1 | 8.392% |
| Hierarchical, 4.5% Huber | 199.0 | 191.1 | 170.9 | 237.6 | 8.125% |
| Hierarchical, squared loss | 204.6 | 192.3 | 169.7 | 246.7 | 8.246% |
| Whole-size candidate, 1.25% Huber | 193.9 | 191.1 | 173.2 | 232.7 | 8.049% |

The hierarchy’s largest gain over pooled NLLS is in combined Fy, about 30 N.
The 1.25% candidate’s 0.076 percentage-point edge came from the exploratory
grid. Nested selection over cutoffs and geometry weighting scored 8.142%,
slightly above the fixed default’s 8.125%. For a new rim on a known size,
the 14% candidate scored 6.248% versus 6.310% for the fixed 4.5% setting.
Treat both candidates as sensitivity checks given the limited geometry
coverage. [Hierarchy holdouts](force/hierarchy/geometry_holdouts.png) · [Cutoff sweep](force/tuning/huber_cutoff_sweep.png) · [16-inch extrapolations](force/baseline/16_inch_predictions.png)

Keep the four original geometry dimensions for transfer. The tire aspect
ratio gives both rims of the same size identical inputs. Adding rim aspect
ratio distinguishes those rims, but the two-ratio model raised matched
whole-size lateral RMSE from 197.4 N to 251.6 N. Adding both ratios to the
original dimensions gave 197.7 N. The detailed ablations are recoverable at
`825580e:analysis/R20_MODELING_REPORT.md`.

## Pressure and moments

The shipped force weights are pressure-blind. A held-out sweep study kept
one latent Pacejka vector across nominal pressures for each specimen. Adding
an external pressure correction to the frozen fit reduced mean nRMSE from
6.282% to 5.757%. Joint fitting with an external pressure term scored 5.638%
under the same protocol. In a separate no-neural-network experiment, a linear
analytical residual reduced 9.094% to 8.809% when the entire size and target
pressure band were omitted. A pressure-only model and the quadratic variants
did worse than the baseline in that test. The pressure work remains research.
[Shared-parameter sweep results](pressure/shared_parameters/holdout_sweep.csv) · [Analytical residual transfer](pressure/analytical_residual/pressure_residual_transfer.png)

The moment API now offers an Mx head attached to the force hierarchy and a
separately trained Mz PINN driven by its force outputs. The measured Mx
calibration retains optional pressure. The new report compares both heads
against direct and pooled least-squares controls on sweep and size
holdouts. [Moment model report](moments/REPORT.md)

## Historical files

The initial build is in Git at `b1f3f55`. Superseded scripts, plots, progress
reports and standalone checkpoints from the previous tree are recoverable
with `git show 825580e:<path>`. The current force and pressure artifacts
are grouped in this directory.
