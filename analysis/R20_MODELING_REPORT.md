# R20 Tire Force Modeling and Geometry Transfer

**Pressure follow-up.** This report covers the pressure-blind studies. The corrected pressure study keeps one latent Pacejka vector per specimen and applies pressure as a separate operating correction. [Shared-parameter pressure validation](r20_shared_pressure/REPORT.md)

## Decision summary

For an R20 tire size and rim setup with no force measurements, start with the **4.5% Huber hierarchical Pacejka model using the four original geometry dimensions**. Use the regularized, geometry-independent pooled nonlinear least-squares model (NLLS) alongside it as a control. The hierarchy improved held-out combined-slip forces over the first regularized geometry model and preserved explicit Pacejka coefficients. The largest gain in whole-size transfer came from regularizing the pooled coefficients. Learned geometry weights and aspect ratios offered little evidence of a repeatable gain.

Use the **whole-size holdout** for an entirely new tire size. Use the **rim-configuration holdout** when another rim width of the same size has measurements for the relevant force channel. The 1.25% and 14% Huber models are useful challengers for these respective cases. They were selected by inspecting those benchmark grids. When a cutoff and geometry variant were selected inside each outer training fold, the procedure scored **8.142%** on unseen sizes, versus **8.125%** for the standing 4.5% model. That is the reason to keep 4.5% as the default.

The 16.0×7.5–10 tire has measured lateral force on both rims. Its longitudinal and combined-slip curves are extrapolations. The available data support model estimates and comparison against pooled predictions for those channels. They provide no measured accuracy bound for those specific tires.

## Data and validation

The source is Calspan TTC Round 9. The benchmark preserves the repository’s sweep selection and excludes straight-line samples where the slip-ratio channel was gated to zero. It uses positive compressive load, converts the TTC lateral-force sign to the model convention, and compares forces in newtons on the same accepted rows.

| Tire size and rim diameter | Rim widths | Measured force families |
|---|---|---|
| 16.0×7.5–10 | 7 and 8 in | Pure lateral |
| 18.0×6.0–10 | 6 and 7 in | Pure lateral, pure longitudinal, combined Fx, combined Fy |
| 20.5×7.0–13 | 7 and 8 in | Pure lateral, pure longitudinal, combined Fx, combined Fy |

The four families are pure lateral force, pure longitudinal force, combined longitudinal force through Gx, and combined lateral force through Gy. The combined benchmarks score the resulting forces in newtons after applying the corrections. In the geometry holdouts, the pure-slip force underneath each combined prediction also comes from the fold-trained model. A correction can perform differently once that pure-slip input has to be predicted.

| Protocol | What was withheld | What the score answers |
|---|---|---|
| Fit-set benchmark | All scored configurations were available to the relevant fits | How closely a model reproduces measurements on known tires |
| Rim-configuration holdout | One tire-size and rim-width combination across the available families | How well the model transfers when another rim of the same size is measured |
| Whole-size holdout | Both rim widths of one tire size across the available families | How well the model transfers when that tire size is absent from training |
| Nested whole-size holdout | A whole size in the outer fold, with selection using rim holdouts inside the outer training set | Whether a training-only rule for choosing geometry and cutoff improves prediction of an unseen size |

There are three whole-size folds for lateral and two for straight-line and combined-slip scoring. Each whole-size straight-line fold has just one measured training size. Overall diameter, section width, and rim diameter change together across those sizes. Pressure also varies within configurations and is outside the force model. These constraints limit the evidence for independent geometry effects and transfer beyond measured operating conditions. [Data and fit protocol](r20/REPORT.md) · [Nested validation details](r20_geometry_tuning/REPORT.md)

## How to read the metrics

For each configuration and force family, residual \(e_i\) is the predicted force minus the measured force on accepted row \(i\). Reference force \(S\) is the 95th percentile of the **absolute measured forces** for that configuration and family.

| Metric | Calculation | Interpretation |
|---|---|---|
| Force RMSE, N | Square root of the mean of \(e_i^2\) | Main force-accuracy measure. Larger misses count more heavily. |
| Normalized RMSE, % | 100 × RMSE / \(S\) | Error relative to a high measured force level. An RMSE of 150 N with a 2,500 N reference is 6%. |
| MAE, N | Mean absolute residual | Typical absolute error, with less emphasis on large misses than RMSE. |
| Bias, N | Mean signed residual | Average error in the model’s force convention. Errors of opposite sign can cancel. |
| p95 absolute error, N | 95th percentile of absolute residuals | Tail error on evaluated samples. About 95% of their absolute errors fall at or below this value. |
| NLLS agreement, N | RMSE between the prediction and the per-tire NLLS force on the same inputs | Agreement with a fitted control. Measured-force RMSE is the accuracy benchmark. |
| First-pass coefficient agreement | RMSE of differences from first-pass labels after dividing each coefficient by its preset scale | Agreement at the coefficient level. Several combinations of coefficients can produce similar forces. |
| Joint-to-tire force discrepancy, N | RMSE between the full hierarchy and its tire-level-only prediction | How much the sweep-level adjustment changes the predicted force. |

Each family RMSE in the tables is the arithmetic mean of its per-configuration RMSEs. For the overall normalized score, average configuration nRMSE within each family, then average the four family means. This gives each channel equal influence even though lateral has six configurations and the other families have four. It also keeps a long test from dominating by row count. An 8% normalized RMSE is relative to the configuration reference force. Near zero force, a pointwise percentage error can be much larger.

Huber is a **training loss**. It is quadratic for small residuals and linear above a cutoff specified as a percentage of \(S\). At the default 4.5%, the transition was about 70–157 N across measured configurations. Squared-loss and Huber-trained models are evaluated with the same force metrics. For a design decision, read the relevant family RMSE and tail error alongside the overall score. [Metric implementation](../code/analysis/r20_benchmark.py) · [Hierarchy diagnostics](r20_hierarchical/holdout_size.csv)

## Findings across the experiments

### Measured tires and the NLLS control

The original workflow fits sweep-level Pacejka shape parameters and then fits the tire-level P or R parameters that govern their variation. The archived PINN uses a four-input multilayer perceptron with two 32-unit hidden layers. Its weights cover longitudinal, Gx, and Gy. The benchmark decoded the checkpoint directly because the public predictor uses the tire’s measured fit when one exists.

| Mean fit-set RMSE | Shipped NLLS | Archived PINN | Direct NLLS on matched inputs |
|---|---:|---:|---:|
| Lateral | 96.3 N | — | 83.8 N |
| Longitudinal | 182.8 N | 180.9 N | 175.3 N |
| Combined Fx | 218.2 N | 142.0 N | 141.1 N |
| Combined Fy | 239.8 N | 146.3 N | 124.9 N |

For combined slip, the matched comparison uses the same shipped pure-slip input for all three models. Refitting the pure-slip curves and then their combined corrections produced 142.2 N for combined Fx and 123.4 N for combined Fy. The new controls fit the deployed equations against measured forces with multiple starts and full-data polishing. These are the best fits obtained in the tested searches. The scores establish calibration quality on known tires. [Measured benchmark figure](r20/measured_benchmark.png) · [Measured force sweeps](r20/force_sweeps.png) · [Direct-fit diagnostics](r20/nlls_diagnostics.json)

### What improved transfer to an unseen size

| Model | Lateral | Longitudinal | Combined Fx | Combined Fy | Mean normalized RMSE |
|---|---:|---:|---:|---:|---:|
| Pooled NLLS without the parameter prior | 267.6 N | 420.3 N | 508.1 N | 289.1 N | 13.956% |
| Pooled NLLS with the parameter prior | 206.4 N | 194.8 N | 178.9 N | 267.7 N | 8.680% |
| Regularized RBF geometry model with NLLS distillation | 198.3 N | 193.9 N | 178.9 N | 253.1 N | 8.392% |
| Joint hierarchy with squared force loss | 204.6 N | 192.3 N | 169.7 N | 246.7 N | 8.246% |
| Joint hierarchy with 4.5% Huber | 199.0 N | 191.1 N | 170.9 N | 237.6 N | 8.125% |
| Geometry-conditioned sweep head with 1.25% Huber | 193.9 N | 191.1 N | 173.2 N | 232.7 N | 8.049% |

1. **Regularize before fitting geometry.** Shrinking the pooled coefficients toward fixed engineering seeds delivered the largest gains, especially for longitudinal and combined Fx. The first geometry model used Gaussian similarity to measured tires to predict bounded coefficient adjustments. Those adjustments decay with distance from measured geometries.
2. **Use the hierarchy for combined slip.** The tire-level head predicts P or R coefficients. The sweep-level head learns bounded corrections to the implied BCDE or BCES terms. Training scores both force paths jointly and uses first-pass NLLS shape labels plus a penalty on local adjustments. Against the regularized RBF model, the 4.5% hierarchy cut whole-size combined Fx by 8.0 N and combined Fy by 15.5 N.
3. **Distinguish force distillation from shape supervision.** The first RBF model’s 75% NLLS-force target barely changed held-out accuracy relative to measured-force training with the same prior. In the Huber hierarchy, adding first-pass labels reduced Gx coefficient disagreement from 0.353 to 0.230 and whole-size force RMSE from 173.9 to 170.9 N.
4. **Choose the loss for the transfer task.** The 1.25% grid winner helped whole-size lateral and combined Fy, with a small increase in combined Fx error. On rim holdouts, the 14% geometry-conditioned model scored 6.248%, versus 6.310% for the existing 4.5% model, mostly through the combined channels. Squared-loss hierarchy training was slightly better for whole-size combined Fx than 4.5% Huber. Huber was stronger for whole-size combined Fy and reduced its mean configuration p95 absolute error from about 562 to 530 N. The nested tuning result favors retaining 4.5% as the default.

The 4.5% hierarchy’s whole-size lateral RMSE ranged from 109.1 to 339.9 N. The 20.5-inch lateral holdout was 305.4 and 339.9 N on its two rims. Those observed errors show how much risk the average can hide. They do not bound the error at a new geometry. [Regularization figure](r20/size_holdout.png) · [Hierarchy holdout figure](r20_hierarchical/geometry_holdouts.png) · [Huber cutoff sweep](r20_geometry_tuning/huber_cutoff_sweep.png) · [Nested validation figure](r20_geometry_tuning/nested_size_validation.png)

### Geometry representation and rim-width sensitivity

The four inputs are overall tire diameter, section width, rim diameter, and rim width. Learning a separate distance weight for each changed mean whole-size error by less than 0.001 percentage point at 4.5% Huber with the shared sweep head. Allowing geometry to affect sweep-level intercepts and load slopes helped more, from 8.125% to 8.099%.

Nominal tire aspect ratio is (overall diameter − rim diameter) divided by twice the section width. Both rims of a given tire size have the same value, so the aspect-only model gives them the same force when operating inputs match. Rim aspect ratio, defined here as rim width divided by rim diameter, distinguishes them.

| Geometry with the same 4.5% sweep architecture | Whole-size lateral RMSE | Rim-holdout lateral RMSE |
|---|---:|---:|
| Four fixed dimensions | 197.4 N | 111.3 N |
| Tire aspect ratio only, learned weight | 247.5 N | 106.3 N |
| Tire and rim aspect ratios only, learned weights | 251.6 N | 156.6 N |
| Four fixed dimensions plus both learned ratio weights | 197.7 N | 111.5 N |

The tire-aspect-only rim result supports transferring a same-size curve as a proxy. Its identical prediction across both widths gives no estimate of the rim-width effect. Using two ratios restores the distinction, but the tested models lost lateral accuracy. With the rim ratio’s influence reduced and a 1.25% cutoff, the two-ratio model tied the matched four-dimension rim result at 110.7 N, while whole-size lateral error remained 244.9 N versus 193.9 N. Retain the original dimensions for a new configuration. [Tire aspect-ratio study](r20_aspect_ratio/REPORT.md) · [Rim aspect-ratio and bandwidth study](r20_rim_aspect_ratio/REPORT.md)

## Workflow for a setup without measurements

| Coverage for the target force family | Primary estimate | How to assess it |
|---|---|---|
| Different rim width on a measured tire size | Four-dimension hierarchy with 4.5% Huber | Compare with the geometry-conditioned 14% candidate, especially for combined slip. Use rim-holdout errors as context. A width beyond the tested range is extrapolation. |
| Entirely unmeasured tire size | Four-dimension hierarchy with 4.5% Huber, with regularized pooled NLLS as the control | Compare with the geometry-conditioned 1.25% candidate. Inspect lateral and combined Fy in particular. Report the nearest measured configurations and prediction spread. |
| Far from measured geometries for that family | Use regularized pooled NLLS as the conservative reference and show the hierarchy as an extrapolation | Agreement is a sensitivity check. Divergence shows dependence on the transfer model. Prediction accuracy at the target remains unknown. |
| 16.0×7.5–10 on a 7- or 8-inch rim | Use the measured calibration for pure lateral. For longitudinal and combined slip, evaluate the hierarchy and pooled predictions as extrapolations. | Evaluate the combined model end-to-end if its pure-slip input changes. Straight-line and combined-slip tests on both rims would validate the missing channels directly. |

Assess coverage **per force family**. Record the closest measured setup, compare dimensions and operating conditions with the measured support, and inspect forces across the load, slip, and camber range the simulation will use. The geometry API reports kernel-scaled distance to the nearest measured configuration. This is a coverage diagnostic with no validated pass threshold. Model spread is a sensitivity range. It is distinct from a statistical interval.

### Run the recommended comparison

Run from the repository root with `code/` on `PYTHONPATH`. The geometry tuple is overall tire diameter, section width, rim diameter, and rim width in inches. Load is positive in N, angles are in degrees, and slip ratio is dimensionless.

```python
from r20_geometry import R20GeometryModel
from r20_hierarchical import R20HierarchicalModel

geometry = (16.0, 7.5, 10.0, 7.0)
conditions = dict(slip_angle_deg=4.0, camber_deg=1.0, slip_ratio=0.08)

default = R20HierarchicalModel()
pooled = R20GeometryModel()
challenger = R20HierarchicalModel(
    "analysis/r20_geometry_tuning/whole_size_candidate.npz"
)

for family in ("gx", "gy"):
    values = {
        "hierarchical": default.predict(family, geometry, 900, **conditions),
        "pooled": pooled.predict(family, geometry, 900, pooled=True, **conditions),
        "whole_size_challenger": challenger.predict(family, geometry, 900, **conditions),
        "support_distance": pooled.support_distance(family, geometry),
    }
    print(family, values)
```

For a new width on a known size, use [the rim candidate](r20_geometry_tuning/rim_candidate.npz) in the comparison. Both challengers are full-data refits of the listed research settings. This study covers steady-state force families for the R20 compound. Tire moments, transients, and transfer across compounds are outside the evaluated scope.

## Detailed results and reproducibility

- [Archived benchmark, direct NLLS controls, and geometry transfer](r20/REPORT.md)
- [Joint Pacejka hierarchy and Huber ablations](r20_hierarchical/REPORT.md)
- [Geometry weights, cutoff search, and nested holdouts](r20_geometry_tuning/REPORT.md)
- [Tire aspect ratio and scalar weighting](r20_aspect_ratio/REPORT.md)
- [Rim aspect ratio and lateral bandwidth sweep](r20_rim_aspect_ratio/REPORT.md)

The linked studies include per-configuration CSVs, parameter exports, figures, and reproduction commands. Across studies, held-out row and sweep counts match for each configuration. Predictor parity, finite-force smoke checks, and recovery of pure-slip forces at zero cross-slip were checked during the individual studies. Those checks cover implementation behavior. The grouped holdouts supply the accuracy evidence.
