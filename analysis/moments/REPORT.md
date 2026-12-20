# R20 moment benchmark

The revised Mz implementation follows the forward-rolling Magic Formula
in Pacejka, *Tyre and Vehicle Dynamics*, second edition, §4.3.2. The fitted
direct Mz control gives the lowest held-out cornering error. The Mz PINN
gives the lowest held-out straight-line error among the tested Mz variants.
Pacejka's alternative Mx formulation in §4.3.5 gave higher error than
the existing Mx controls on this TTC dataset.

## Mz equations and controls

The trail multiplies the lateral force with the longitudinal-slip-induced
lateral shift subtracted. The residual torque and longitudinal-force arm
follow (4.E47) and (4.E76). The trail and residual use the equivalent angles
in (4.E77–78) with the small stiffness-denominator regularizer. A zero-slip
row uses the pure-side-slip equations independently of the other rows in a
batch.

The implementation assumes forward rolling and no turn slip. It uses the
steady-state geometric approximation for the cosine projection and the
existing force models' nominal lateral load. The book's preferred
`qBz9 = 0` is fixed. The pooled and direct controls fit the book coefficients
to torque. The independently trained PINN adds bounded corrections to
those coefficients and evaluates the same equations. Its Huber cutoff stays
at 4.5% of the training moment scale. The force carriers stay frozen during
moment fitting.

| Mz test | Direct NLLS | Pooled NLLS | PINN |
|---|---:|---:|---:|
| Held-out sweeps, cornering | **16.09%** | 19.68% | 18.96% |
| Held-out sweeps, straight-line | 37.38% | 38.25% | **36.57%** |
| Held-out tire size, cornering | — | **33.66%** | 38.46% |
| Held-out tire size, straight-line | — | 43.45% | **43.33%** |

The former pooled control scored 29.58% on held-out cornering sweeps and
41.43% on straight-line sweeps. The new fit also uses a larger, matched
training sample. On whole-size tests, the new PINN scored higher error than
its previous 33.62% cornering and 39.53% straight-line results. Those size
tests cover three cornering sizes and two straight-line sizes. The 0.12
percentage-point straight-line advantage over pooled NLLS is small.

## Alternative Mx formulation

Equations (4.122–124) use a load-dependent nonlinear lateral-force moment
arm. I fit the six coefficients as written and also tested a separate
linear camber extension. The basic QSX controls remain available.

| Mx test | Basic pooled least squares | (4.122–124), pooled | (4.122–124) + camber, pooled |
|---|---:|---:|---:|
| Held-out sweeps, cornering | **12.46%** | 31.17% | 28.49% |
| Held-out sweeps, straight-line | **38.71%** | 58.80% | 60.26% |
| Held-out tire size, cornering | **14.64%** | 32.75% | 30.65% |
| Held-out tire size, straight-line | **42.52%** | 59.21% | 62.12% |

The matched per-tire sweep controls tell the same story. Basic least
squares scored **10.13% cornering and 35.89% straight-line**. The nonlinear
book form scored **30.54% and 55.69%** and the camber extension scored
**24.97% and 55.58%**. The existing direct pressure-aware cornering control
remains the best tested measured Mx option at **8.13%**.

A dedicated fit using only rows within 0.25° of zero camber scored
23.71% on held-out cornering sweeps and 63.65% on straight-line sweeps.
The basic pooled control scored 12.01% and 36.13% on those same rows.

## Protocol and use

The tables report the mean per-tire normalized RMSE. Each tire's RMSE is
divided by the 95th percentile of absolute measured moment for the test
regime. The six cornering configurations and four straight-line
configurations use the same complete-sweep splits as the prior benchmark.
Force refits for the size tests omit the entire held-out size. The main Mz
and pooled Mx comparisons match force carriers and training rows. The Mx
direct QSX solve uses every available training row. Mz diagnostics record
solver status and Jacobian rank. With no longitudinal force in the
training rows, the four arm coefficients are fixed to zero. The 16-inch
configurations have no measured straight-line moments.

```python
import tire_predict as tp

geometry = (19.0, 6.5, 10.0, 7.0)
mz = tp.aligning_moment(900, 4, 0.08, geometry=geometry)
mz_known = tp.aligning_moment(900, 4, tire="180X60_R20_60", model="nlls")
mx_book = tp.overturning_moment(900, 4, geometry=geometry, model="pacejka")
```

Use `model="pooled"` for the pooled book Mz fit or `model="legacy"` to
reproduce the original cornering calibration. The Mx alternatives are
`model="pacejka"` and `model="pacejka_camber"`. The default measured Mx path
keeps the basic QSX calibration and its optional pressure term.

From the root, run the benchmark with the TTC data directory for your workspace.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/analysis/r20_moment_benchmark.py --data-dir ../tire_model_old/data
python code/analysis/plot_r20_moments.py
```

[Per-tire results](moment_accuracy.csv) · [Fold error totals](moment_folds.csv) ·
[Solver diagnostics](solver_diagnostics.json) · [Benchmark figure](moment_accuracy.png)
