# R20 Rim Aspect Ratio and Lateral Force

Rim aspect ratio lets the model distinguish rim widths within a tire size. The first test did not improve lateral geometry transfer. Keeping the existing four dimensions and adding the two aspect weights changed lateral error by less than 0.4 N at the current Huber cutoff.

## Geometry and validation

Rim aspect ratio is rim width divided by rim diameter. Tire aspect ratio remains nominal sidewall height divided by section width. For the 16.0×7.5–10 tire, the two rim aspect ratios are 0.70 and 0.80, while the tire aspect ratio is 0.40 for both.

The two-ratio models use tire and rim aspect ratio as their sole geometry inputs. The initialization, tire-level head, and sweep-level head all use the same representation. The first runs used Gaussian bandwidths of 0.15 for tire aspect ratio and 0.10 for rim aspect ratio. I tested fixed bandwidths, one learned distance multiplier per ratio, and the two learned multipliers added to the four fixed raw dimensions. The same Round 9 rows, NLLS supervision, and splits were used as in the previous benchmark. The main comparison uses a 4.5% Huber cutoff. The established 1.25% and 14% settings were also scored.

## Lateral force RMSE

Values are means of per-configuration RMSE in newtons. The four-dimension control uses the same geometry-conditioned sweep head as the ratio variants.

| Geometry inputs at 4.5% Huber | Entire size omitted | One rim configuration omitted |
|---|---:|---:|
| Four fixed dimensions | 197.4 N | 111.3 N |
| Tire aspect ratio only, learned weight | 247.5 N | 106.3 N |
| Tire and rim ratios only, fixed bandwidths | 252.6 N | 159.7 N |
| Tire and rim ratios only, learned weights | 251.6 N | 156.6 N |
| Four fixed dimensions plus both learned ratio weights | 197.7 N | 111.5 N |

The two-ratio model produces different forces on different rim widths. The previous tire-only ratio ties those predictions when the other inputs match. Its rim-holdout score comes from transferring a same-size curve across rims and does not establish that it captures rim-width sensitivity.

I also widened the rim bandwidth from 0.10 to 0.20, 0.35, and 0.60, progressively reducing the rim ratio’s influence. With a bandwidth of 0.60 and the 1.25% Huber cutoff, lateral RMSE recovered to **110.7 N** for rim holdouts, effectively tied with the matched four-dimension model at that cutoff. Whole-size lateral RMSE was still **244.9 N**, compared with **193.9 N** for the matched four-dimension model. The existing predictor remains the default.

## Reproduce and inspect

The 4.5% full-data exports are opt-in through `R20HierarchicalModel(path)`. The evaluator takes the same four geometry dimensions in inches and calculates the ratios internally.

[Two learned ratios](tire_rim_weighted.npz) · [Two ratios with fixed bandwidths](tire_rim_fixed.npz) · [Added ratio weights](tire_rim_added.npz) · [Whole-size results](holdout_size.csv) · [Rim-holdout results](holdout_configuration.csv) · [Whole-size bandwidth sweep](holdout_size_bandwidth.csv) · [Rim-holdout bandwidth sweep](holdout_configuration_bandwidth.csv)

From the repository root, with the fitting dependencies and existing NLLS controls available:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python code/analysis/r20_aspect_ratio.py \
  --data-dir ../tire_model_old/data --workers 6 --include-rim
python code/analysis/r20_aspect_ratio.py \
  --data-dir ../tire_model_old/data --workers 6 --rim-bandwidth-sweep
```
