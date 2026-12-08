# Tire parameters and fitting code

Everything from the least-squares fits, in one place. Calspan TTC Round 9.

## Read this first: the MZ matrix is transposed

`second_pass_MZ` indexes `BCDE_params[0]` .. `[8]` and then subscripts per
segment (`D_t[0]`, `D_t[i]`), so it needs shape **(9, n_segments)**.

Every other second pass takes **(n_segments, 6)** and indexes `[:, 0]`.

`low_level_params_MZ/BCDE_params_<tire>.npy` is already `(9, n_seg)`:

    import numpy as np, magic
    BCDE = np.load("low_level_params_MZ/BCDE_params_205X70_R20_70.npy")
    lat  = np.load("high_level_params/npy/lat_205X70_R20_70.npy")
    lng  = np.load("high_level_params/npy/long_205X70_R20_70.npy")
    gx   = np.load("high_level_params/npy/GX_205X70_R20_70.npy")
    gy   = np.load("high_level_params/npy/GY_205X70_R20_70.npy")
    r = magic.second_pass_MZ(cases, lat[-1], 1, BCDE, x0_Q, lat, lng, gx, gy)

Passing `(n_seg, 9)` instead raises IndexError above 9 segments and silently
fits nonsense at or below 9.

## Using the model

Use NumPy with the prediction modules and weight bundle in [code/](code/).
Select the direct force-space NLLS fit for a measured configuration, or pass
geometry for an R20 transfer estimate.

    import tire_predict as tp

    fy = tp.lateral_force(900, 4, tire="16.0X7.5-10 R20 7.0", model="nlls")
    geometry = (19.0, 6.5, 10.0, 7.0)  # tire diameter, section width, rim diameter and width in inches
    fx, fy = tp.combined_force(900, 4, 0.08, geometry=geometry)
    fx_pooled, fy_pooled = tp.combined_force(900, 4, 0.08, model="pooled")

Geometry input selects the 4.5% Huber hierarchy by default. Compare an
unmeasured setup with the regularized pooled NLLS control. Use
`tp.force_model_catalog()` for the weight sets and `tp.force_model_coverage()`
with a tire or geometry to check which force families have measurements.
The two 16-inch tires have measured lateral fits only.

Existing calls with a named tire and no explicit `model` retain the embedded
calibration and the legacy `source` fallback rules. The moment functions
continue to use their separate calibration. See the [weight selection and
usage guide](code/USAGE.md) and the [R20 force modeling
report](analysis/R20_MODELING_REPORT.md).

## Layout

    pinn/                      PINN predictions and full network weights
    code/                      prediction modules, runtime weights, fitting and verification
    high_level_params/         second-pass vectors: lateral, longitudinal,
                               G_x, G_y, MX. CSV plus npy in magic.py's order
    low_level_params_MZ/       MZ per-segment coefficients, 429 segments,
                               all 6 tires, ready for second_pass_MZ
    figures/                   plots

`high_level_params/npy/<spec>.npy` are the vectors `tm_lat`, `tm_long`, `GX`
and `GY` take directly. Pure-slip vectors are `[params..., diameter_in, F_z0]`
(lateral 24 long, longitudinal 16); the G families are bare parameters.

## What is fitted and what is not

| family | state |
|---|---|
| lateral, longitudinal, G_x, G_y | second pass done, 18 specs |
| MX (`MX_*`) | done, all 6 tires, exactly `fit_MX` |
| MX + pressure (`MXP_*`) | done, an EXTENSION, see below |
| MZ low level | done, 429 segments, all 6 tires |
| MZ high level (36 Q-params) | done for the 4 tires with straight-line data |
| MY | does not exist, no MY channel in the data |

## MZ: two things to decide

**`B_t` is set by its bound, not by the data.** It sits at the upper bound in
51% of segments (32-67% by tire), and sweeping the cap moved it from 180 to
2,397 with the residual flat at 13-16%. It lives inside `arctan(B_t*alpha_t)`,
which saturates. So treat the shipped `B_t` as conditional on a stated bound,
not measured. The second pass is deliberately not run yet, because fitting 36
Q-params on top would spread that through all of them. Preference: tie `B_t` to
the lateral stiffness rather than fit it free.

**Pneumatic trail looks right**, which matters more: `D_t` medians are
0.030-0.042 m and never hit a bound in any of the 429 segments.

Sensitivity, median of `||dr/dtheta|*|theta|/||r||` over all segments:

    E_t 82.3   C_t 36.0   B_t 4.05   D_t 2.56   D_r 1.88
    C_r 1.45   S_arm 0.44   B_r 0.35   S_ht 0.29

Trail shape terms dominate by one to two orders of magnitude. `B_r`, `S_ht` and
`S_arm` are weakest, so cut there first if the second pass needs fewer.

`S_arm` is 0 for both 160X75 specs, per your call to neglect F_x where there is
no data. That is exact, not approximate: with `S_arm = 0` the residual is
bit-identical (`0.0e+00`) whichever donor long/gx vectors are passed, which is
why MZ covers all 6 tires rather than 4.

## Accuracy

Held out, GroupKFold by segment:

    MX                10.1% of p95 abs MX   (8.2% with pressure terms)

In-sample fit diagnostics, NOT performance:

    lateral 3.2-4.7%   longitudinal 6.1-7.9%   G_x 8.2-8.8%   G_y 10.0-18.3%
    MZ low level 13.3-16.8% per tire

MZ has no held-out number because the part that would generalise is the second
pass, which is not run.

## Pressure

Nothing in the force fits reads the `P` channel, and every lateral spec pools
6-9 distinct inflation pressures spanning ~45-101 kPa. `corr(P, F_z)` is +0.028
across 429 segments, so it is an independent variable, not a disguised load
effect. Adding three linear pressure coefficients to MX cut held-out error from
10.1% to 8.2%, with `QSX3p` negative in all six tires and `QSX2p` positive in
all six. So the force residuals carry unmodelled pressure variance too.

`MXP_*` is that extension. It is held in `fit_pipeline`, NOT in `magic.py`,
since the physics in that file is yours. Awaiting your review.

## magic.py fixes in this bundle

16 authorised fixes. The one that matters for the moments: `fit_MX` and
`fit_MY` built residuals with `np.vstack` over arrays already `.squeeze()`d to
1-D, so vstack read them as rows and demanded equal segment lengths. `fit_MX`
raised for all 6 tires. Now `np.concatenate`. The second passes are unaffected
because they stack un-squeezed `(n,1)` columns.

## Reproducing

    python run_baseline.py          # all 30 specs
    python audit_literals.py        # every literal in all 18 blocks vs source
    python verify_mx.py             # MX closed form == fit_MX's own optimum
    python tire_predict.py          # standalone model == magic.py (0.000e+00)
    python analysis/mz_first_pass.py

`tire_predict.py` is standalone, numpy only, parameters embedded. It needs no
other file in this bundle.
