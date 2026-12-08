# R20 Aspect Ratio Benchmark

Nominal aspect ratio was competitive for longitudinal and combined Fx predictions. As the sole geometry input, it increased lateral and combined Fy error on unseen tire sizes. Adding it as the only learned weight on top of the existing fixed geometry distances left accuracy essentially unchanged.

## Setup

Aspect ratio is `(overall tire diameter − rim diameter) / (2 × section width)`. The three available R20 sizes have nominal ratios of 40.0% for 16.0×7.5–10, 66.7% for 18.0×6.0–10, and 53.6% for 20.5×7.0–13. Both measured rim widths for a given size share the same nominal ratio.

The aspect-only variants replace geometry at both levels of the hierarchical model and in its training initialization. They use one Gaussian center per distinct ratio, with a reference bandwidth of 0.15 in ratio units. One version fixes that bandwidth and the other learns a single multiplier on squared ratio distance per force family. The added-aspect version keeps the existing distances and learns a single, regularized nonnegative multiplier on squared aspect-ratio distance. All versions use the same force equations, first-pass supervision, and holdout splits as the earlier benchmark.

## Results

Mean normalized RMSE weights the four force families equally. The table holds the Huber cutoff at 4.5% of each configuration’s 95th-percentile absolute force. The earlier 1.25% and 14% settings were also checked.

| Geometry feature | Whole tire size held out | One rim configuration held out |
|---|---:|---:|
| Current hierarchy | 8.125% | 6.310% |
| Four fixed dimensions with geometry-conditioned sweep head | 8.099% | 6.282% |
| Aspect ratio only, fixed bandwidth | 8.933% | **6.141%** |
| Aspect ratio only, learned weight | 8.921% | 6.144% |
| Four fixed dimensions plus one learned aspect-ratio weight | 8.101% | 6.282% |

Against the matched four-dimension sweep head at 4.5%, the learned aspect-only model changed whole-size force RMSE as follows.

| Force family | Four dimensions | Aspect ratio only |
|---|---:|---:|
| Lateral | 197.4 N | 247.5 N |
| Longitudinal | 191.1 N | 190.4 N |
| Combined Fx | 170.8 N | 168.2 N |
| Combined Fy | 237.2 N | 259.9 N |

The aspect-only rim score benefits from sharing one curve across both rims of each size. At the same load, slip and camber, that model predicts identical force on both rims. It therefore has no way to estimate the effect of a rim-width change. In the whole-size test, using aspect ratio alone increased both lateral errors on the 16-inch tire by more than 60 N. The 16-inch tires still have lateral measurements only.

The 4.5% cutoff gave the lowest aggregate RMSE of the three tested cutoffs for both aspect-only variants. Adding the aspect weight on top of fixed dimensions gave similarly small changes at the other cutoffs. In the full-data fit, the learned aspect multipliers ranged from below 0.000001 to 0.00124, so that term contributed very little to the geometry distance under the tested regularization. The current hierarchy remains the default.

## Files

Use `R20HierarchicalModel(path)` from `code/r20_hierarchical.py` to load any full-data 4.5% export. Each accepts the same four geometry dimensions in inches. The aspect-only models calculate the ratio internally.

[Weighted aspect-only model](aspect_weighted.npz) · [Fixed aspect-only model](aspect_fixed.npz) · [Added aspect weight model](aspect_added.npz) · [Whole-size scores](holdout_size.csv) · [Rim-configuration scores](holdout_configuration.csv) · [Fit-set scores](all_fit.csv)

Reproduce the benchmark from the repository root with the existing fitting dependencies and saved NLLS controls.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/analysis/r20_aspect_ratio.py \
  --data-dir ../tire_model_old/data --workers 6
```
