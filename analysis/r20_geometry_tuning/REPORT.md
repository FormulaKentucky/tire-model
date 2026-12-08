# R20 Geometry Weights and Huber Cutoff

The sweep-level geometry adjustment lowered mean force error modestly. Learning a separate distance weight for each geometry dimension produced little additional improvement. The best tested Huber cutoff depended on what was held out. An entire tire size favored 1.25% of the reference force. A new rim width on a known tire size favored 14%.

## What changed

- **Learned distance weights.** Each force family can learn four positive weights on squared differences in overall diameter, section width, rim diameter and rim width. These change how strongly the model borrows from each measured tire. The weights start at 1, are bounded between one-third and three, and are penalized for drifting away from 1.
- **Geometry-conditioned sweep coefficients.** The sweep head now has an optional per-geometry adjustment to its coefficient intercepts and load slopes. The model blends these adjustments with the existing Gaussian kernel, so their influence decays away from measured geometries.
- **Huber cutoff.** The force loss becomes linear above the chosen fraction of each configuration’s 95th-percentile absolute measured force. The grid covered 0.25% through 14% and included squared loss. I kept the coefficient supervision, regularization and sweep sampling fixed. The fixed-geometry 4.5% setting reproduced the previous benchmark exactly.

## Exploratory grid

The selection metric is mean normalized force RMSE, with equal weight for lateral, longitudinal, combined Fx and combined Fy. Each configuration’s normalization uses its own reference force. Models in the table were fitted to the training data of each fold. The winning setting in each column was chosen after inspecting those holdout scores.

| Setting | Whole size omitted | One rim configuration omitted |
|---|---:|---:|
| Current hierarchy, 4.5% | 8.125% | 6.310% |
| Learn distance weights, 4.5% | 8.124% | 6.311% |
| Condition sweep head on geometry, 4.5% | 8.099% | 6.282% |
| Both geometry changes, 4.5% | 8.093% | 6.286% |
| Geometry-conditioned sweep, 1.25% | **8.049%** | 6.326% |
| Geometry-conditioned sweep, 14% | 8.169% | **6.248%** |

For whole-size transfer, the best score was essentially flat from 0.75% to 1.25% with the geometry-conditioned sweep head. At 1.25%, the force loss became linear at about 20–43 N. The best fixed-geometry score was 8.064%, so learning a sweep geometry adjustment brought a further 0.015 percentage-point reduction after tuning the cutoff. Adding learned distance weights to the same 1.25% model gave 8.050%.

| Force channel | Whole-size current | Whole-size 1.25% | Rim current | Rim 14% |
|---|---:|---:|---:|---:|
| Lateral | 199.0 N | 193.9 N | 112.2 N | 112.4 N |
| Longitudinal | 191.1 N | 191.1 N | 182.2 N | 183.4 N |
| Combined Fx | 170.9 N | 173.2 N | 166.1 N | 163.3 N |
| Combined Fy | 237.6 N | 232.7 N | 154.4 N | 151.7 N |

The whole-size setting helped lateral and combined Fy while increasing combined Fx error. The rim setting helped both combined-slip channels while pure-force errors moved slightly upward. In the full-data weighted candidate, most learned distance multipliers remained near 1, with the largest change in the Gx rim-width multiplier at 0.90. Three tire sizes and the correlation between overall and rim diameter limit what these weights can say about individual physical dimensions.

[Huber sweep figure](huber_cutoff_sweep.png) · [Whole-size grid](holdout_size_fixed-metric-sweep-both.csv) · [Whole-size low cutoffs](holdout_size_fixed-metric-sweep-both_low.csv) · [Rim grid](holdout_configuration_fixed-metric-sweep-both.csv) · [Rim low cutoffs](holdout_configuration_fixed-metric-sweep-both_low.csv)

## Nested tuning on unseen sizes

For each outer size holdout, an inner leave-one-rim-configuration-out sweep chose the setting using the remaining data. The candidate set combined the four geometry settings with 0.5%, 1.25%, 2.5%, 4.5%, 9%, 14%, and squared loss. A second selection policy tuned the cutoff with geometry fixed. Each selected model was refit on the outer training configurations and scored only then on the omitted size.

| Selection procedure | Mean normalized RMSE | Lateral | Longitudinal | Combined Fx | Combined Fy |
|---|---:|---:|---:|---:|---:|
| Current hierarchy, 4.5% | 8.125% | 199.0 N | 191.1 N | 170.9 N | 237.6 N |
| Tune cutoff only | 8.174% | 202.3 N | 191.5 N | 170.3 N | 240.7 N |
| Tune cutoff and geometry | 8.142% | 200.4 N | 191.4 N | 170.0 N | 240.2 N |

Inner tuning selected the geometry-conditioned sweep head in all three folds. It picked 14% when the 16-inch size was omitted and 9% when either larger size was omitted. The nested tuning procedures did not improve mean normalized error over the existing 4.5% model. The 1.25% result is an exploratory whole-size candidate.

This test measures how well a rim-based tuning procedure transfers to an unseen size. Only two tire sizes have straight-line and combined-slip measurements, so when one of those sizes is omitted, inner tuning can only compare rim widths within the other measured size for those force channels. The two 16-inch variants still need measured straight-line and combined-slip validation.

[Nested validation figure](nested_size_validation.png) · [Nested force results](nested_holdout_size.csv) · [Inner selections](nested_selection.json)

## Model files and reproduction

The exploratory winners were refit on all the data and saved as opt-in NumPy models. `whole_size_candidate.npz` uses the sweep geometry adjustment and 1.25% Huber. `rim_candidate.npz` uses the sweep geometry adjustment and 14% Huber. `weighted_geometry_candidate.npz` includes both geometry changes and uses 1.25% Huber. Load any of them with `R20HierarchicalModel(path)`. The existing 4.5% model remains the default.

From the repository root, with NumPy, SciPy and PyTorch available for fitting:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for protocol in holdout_size holdout_configuration; do
    python code/analysis/tune_r20_geometry.py \
      --data-dir ../tire_model_old/data --protocol "$protocol"
    python code/analysis/tune_r20_geometry.py \
      --data-dir ../tire_model_old/data --protocol "$protocol" --low-cutoffs
done
python code/analysis/tune_r20_geometry.py \
  --data-dir ../tire_model_old/data --protocol nested_holdout_size
python code/analysis/tune_r20_geometry.py \
  --data-dir ../tire_model_old/data --protocol refit
python code/analysis/plot_r20_geometry_tuning.py
```

All three exports passed vectorized force checks on the measured geometries and an intermediate geometry. Gx and Gy recover their pure-slip forces at zero cross-slip.
