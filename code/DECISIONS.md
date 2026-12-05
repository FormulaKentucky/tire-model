# Decisions

Live record for the neural parameter-estimation work. Why things are the way
they are, what has been verified, and what is still open.

For the earlier NLLS plus Gaussian Process pipeline, see
`docs/DECISIONS-mf-gp.md`. That work targeted a 20-parameter lateral formula
and its numbers do not transfer to the current 22-parameter form.

Rewritten 2026-08-27, after the config-driven pipeline and the NLLS baseline
landed. The previous version asserted an identifiability pattern since partly
disproven, and contained a contradiction between decision 1 and the Goal
diagram. Both are resolved below.

## Goal

Predict Magic Formula parameters from tire geometry, instead of fitting each
tire spec independently.

An MLP maps geometry to P or R parameters. The Magic Formula itself is
hardcoded from `magic.py` and has zero trainable parameters. Gradients flow
through the physics to the MLP weights.

```
geometry -> [MLP with bounded heads] -> P/R params
         -> magic.py expressions -> B,C,D,E,S_h,S_v
         -> force -> loss against measured FX/FY
```

Loss is measured **against force**, not against the first pass's per-segment
B,C,D,E. See decision 2.

The deliverable is recoverable P and R parameters, not force predictions. A
black-box force regressor would not hand off to lap sim and is not what this
is.

Two independent networks: one lateral, one longitudinal. Combined slip is what
the G factors handle. Aligning torque is out of scope.

Scope for the first version is **all 18 specs** — lateral, longitudinal, G_x
and G_y.

## Decisions

**1. Build on `magic.py`, do not reimplement it.**
`magic.py` is the reviewed, canonical physics. The neural framework transcribes
its expressions into a differentiable form and changes nothing about them. Sign
conventions in particular have been verified by the author and are not revised
here. Anything that looks wrong gets reported, not patched.

Scope note, because the previous version of this file was contradictory: this
decision governs **the expressions**, not the objective. The objective is
decision 2, and it deliberately differs from what `magic.py`'s second pass
optimizes. Transcribing `tm_lat` faithfully while choosing a different quantity
to minimise are compatible; the old text read as if it promised both would be
unchanged, which was never achievable.

**2. Loss is measured against force. (William, 2026-08-27)**
`magic.py` fits in two stages: a per-segment NLLS first pass produces
B,C,D,E,S_hy,S_vy, and `second_pass_y` then fits the 22 P-parameters to *those
coefficients* rather than to measured force. The neural framework instead runs
`tm_lat` / `tm_long` end to end and compares predicted force to measured FY/FX.

Two reasons, one structural and one measured.

Structural: it removes the non-differentiable first pass from the middle of the
pipeline, and trains on every measured row rather than on six summary numbers
per segment.

Measured: the two-stage objective sums residuals living on incompatible scales.
From the fitting bounds at `magic.py:646-652`, D ranges over 0..~3000 while
S_hy is confined to ±0.075. Least squares squares those, so a D error of 1000
contributes 1e6 to the cost while an S_hy error of 0.05 contributes 0.0025. The
optimizer is effectively blind to the shift parameters. This is not a
hypothesis — the baseline measured H-family relative uncertainty at 167 against
D-family at 0.0022 (see Measured Constraints). In force space every residual is
in newtons, and the shift parameters directly control where the curve crosses
zero, which the rig measured thousands of times.

Consequence to keep in mind: results are **not** directly comparable to the
NLLS baseline, because the two minimise different quantities. The baseline
remains the reference for parameter *consistency* (decision 3), not for loss
value.

**3. Joint training is the point, not just convenience.**
The alternative is fitting each spec by NLLS as today, then regressing the
resulting parameter vectors against geometry. That baseline now exists
(`outputs/baseline_params.parquet`). The argument for joint training is that
several P parameters are weakly identified, so each per-spec vector is an
arbitrary point on a flat region of the loss surface rather than a determined
value. Regressing geometry against arbitrary points fits noise. Shared MLP
weights cannot pick a different branch per tire, which acts as a regularizer
forcing a consistent choice across specs.

This is measurable, and it should be measured: are recovered parameters more
consistent across specs than the independent NLLS fits are?

**4. Bounds come from `magic.py`, enforced via squashed output heads.**
Every bound, window, threshold, and x0 seed in `magic.py` was hand-tuned
against this data. None are invented or borrowed from other implementations.
Networks cannot take hard box bounds, so bounds are enforced by scaling sigmoid
or softplus heads into the fitted range. Note the behavioral difference: NLLS
can sit exactly on a bound, a squashed head only approaches it asymptotically.

**5. GroupKFold by segment, always.**
Adjacent raw points within one sweep are near-duplicates. A random row split
leaks and produces held-out error that looks good for the wrong reason.
In-sample RMSE and R-squared are never reported as performance.

**6. Parquet for artifacts, not pickles.**
Fitted parameters should be readable without importing this code.

**7. The Gaussian Process layer stays parallel, undecided.**
On the earlier pipeline the GP improved lateral held-out RMSE by 76 to 88
percent and did essentially nothing for longitudinal. Whether that still holds
once a parameter decoder exists is an empirical question to test after the
decoder works, not a decision to make now. Do not entangle the two.

## Measured Constraints

Measured on the 22-parameter form from `outputs/baseline_*.parquet`,
2026-08-27. Replaces the previous "Inherited Constraints", whose numbers came
from the 20-parameter work and which asserted one pattern since disproven.

**Parameter identifiability.** Median relative standard error
(`std_err / |value|`) across the 6 lateral specs, from
`residual_variance * pinv(J'J)`:

| family | median rel. std err | verdict |
|---|---|---|
| D | 2.20e-03 | well identified |
| V | 2.29e-02 | well identified |
| K | 1.44e+00 | **marginal** |
| C | 3.61e+00 | marginal |
| E | 1.98e+01 | poorly identified |
| H | 1.67e+02 | poorly identified |

The earlier claim that "the D, K, and V families were consistently well
identified" is **wrong for K** at 22 parameters — its uncertainty exceeds its
own magnitude. D and V hold. The H and E half of the claim holds and is if
anything understated.

The mechanism is the scale imbalance described in decision 2, which is why
decision 2 is expected to change this picture rather than inherit it.

**Rank deficiency at the solution.** Four of 18 specs have Jacobians of less
than full rank, meaning some parameter combinations are unrecoverable from this
data rather than merely uncertain:

| spec | rank | condition |
|---|---|---|
| GY_180X60_R20_60 | 12/15 | 4.02e+17 |
| GY_180X60_R20_70 | 14/15 | 1.37e+15 |
| GY_205X70_R20_80 | 14/15 | 7.16e+12 |
| long_180X60_R20_70 | 13/14 | 2.94e+10 |

Full rank but ill-conditioned above 1e9: `lat_205X70_R20_80` (1.29e+10),
`lat_205X70_R20_70` (9.81e+09), `long_180X60_R20_60` (2.51e+09),
`lat_180X60_R20_70` (2.14e+09).

Three of the four rank-deficient specs are G_y, which is also the family
carrying a known channel defect and a 100-evaluation limit. Treat G_y as the
least trustworthy layer.

**Sample size.** The lateral network has 6 training examples across 3 tire
sizes; longitudinal, G_x and G_y have 4 each across 2 sizes. Geometry supplies
roughly three informative dimensions — section width, diameter, rim width.
`R20` is constant across the entire dataset and carries no information, and
`C2000` appears only on the 16.0X7.5-10.

This is not enough to generalise to an untested tire size, and a good held-out
number must not be read that way. The defensible claim is decision 3's: shared
weights force one consistent parameter choice across the tires that *were*
tested.

**Other.** Fitting bounds and segmentation thresholds are hand-tuned against
received data, not derived from spec sheets, and one rim width and compound
combination the team wanted was never received. `160X75_R20_70` is the lateral
spec matching the tire the team actually runs; it is also the best-conditioned
lateral fit (1.80e+06) and converged in the fewest evaluations. Prioritize it
when judging real-world fit quality.

## Known Defects In `magic.py`

Reported, not patched. These go to the repo owner. The first three block the
differentiable transcription; the rest affect results.

| Defect | Effect |
|---|---|
| `tm_long:1063-1067` trailing commas make `D_x`, `C_x`, `B_x`, `S_hx`, `E_x` 1-tuples | Numerically identical today — numpy coerces back. **torch will not.** Blocks transcription. |
| `tm_lat:1027` `B_y` denominator lacks the `1e-8` guard `second_pass_y:296` has | Fit and predict disagree near zero load. **Decision 2 puts `tm_lat` directly in the training path, so this matters more now, not less.** |
| `first_pass_GY:1379` multiplies a 6-tuple by an array | numpy coerces it and it lands on its feet by accident. Will not transcribe. |
| `np.sign()` argument inside `E_y` differs between `second_pass_y:298` and `tm_lat:1029` | `:298` subtracts the full `S_vy`; `:1029` subtracts only `S_vy_gamma`. Decision 2 settles *which the network uses* — `tm_lat`'s — but the two still disagree, and the owner should confirm `tm_lat:1029` is intended. |
| `first_pass_GY:1364` reads gamma from the `SA` channel, not `IA` | Every other function reads camber from `IA`. Changes numbers; all G_y results carry it. |
| `if (G_x.any() > 1)` always False (`:1102`, `:1381`) | `.any()` returns a bool, so the penalty branch never runs and `G_x` is unconstrained above 1. |
| `second_pass_x:736` omits the `1e-8` guard that `:769` has | Segment 0 is treated differently from every other segment in all 4 longitudinal fits. `docs/DECISIONS-mf-gp.md` records this same defect as fixed in the earlier pipeline. |
| `second_pass_GY:1439` uses `alpha = np.tan(...).mean()` where `:1415` keeps the full array | Segment 0 differs in both shape and value from all later segments. |
| `GX_180X60_R20_70:1349` hstacks an `F_z0` its block never defines | Leaks the previous block's value — the wrong spec. Affects only the stored 8th element, not the fit. Baseline stores bare `result.x` for all 4 G_x specs and records `fz0_used` separately. |
| All four G_y second passes use `max_nfev=int(1e+2)` | Every other second pass uses `1e+8`. All four G_y fits stop on this limit, not on convergence. |
| `magic.py:619` comment reads `Rim_Width=6.0` | Block loads runs 30/31/32 and assigns `lat_180X60_R20_70` (7.0"). Cosmetic. |

## Open Questions

- **Which `E_y` is intended.** `second_pass_y:298` and `tm_lat:1029` disagree.
  Decision 2 means the network uses `tm_lat`'s; the owner should confirm that
  is the correct physics rather than the accident.
- Compound is confounded with size on the 16.0X7.5-10 tire, the only one
  carrying a `C2000` designation. Any geometry effect learned for it may partly
  be compound.
- Combined-slip fits derive from `straight_SI`, which covers two tire sizes
  while lateral pure slip covers three. The G_y layer therefore has less
  geometry coverage than the lateral pure-slip layer.
- Pressure is not a regression input. Adding it later is additive. The `.mat`
  files carry a `P` channel that nothing currently reads.
- No transient model exists anywhere in the stack. Both the Magic Formula and
  the GP are steady-state, so nothing describes relaxation-length dynamics or
  drift across a stint. Possible future work, deliberately not in scope.
- The raw TTC data is committed to this repo. Licensing needs confirming.
- `requirements.txt` pins `scipy>=1.11`. scipy changed the `method='lm'`
  default `x_scale` from `1.0` to `'jac'` in **1.16.0**, so that floor permits
  two different solver behaviours. It should be pinned exactly.

## Environment Of Record

The baseline was produced on Python 3.14.5, numpy 2.5.2, scipy 1.18.1,
pandas 3.0.5, pyarrow 25.0.1. torch is not yet installed and has no verified
3.14 wheel.

## Log

### 2026-08-27 — Config-driven pipeline (Task 0) and NLLS baseline (Task 1)

`magic.py`'s 18 hand-run blocks are now driven from config in
`fit_pipeline.py`. `magic.py` itself changed only by prefixing `# ` to the 75
driver lines of its two live blocks so the module is importable; a diff check
confirms 0 lines changed by anything other than that prefix.

**Acceptance: bitwise.** Both previously-live specs reproduce the reference
captured from unmodified `magic.py` exactly — all 38 values, every delta
`0.000000e+00`. `audit_literals.py` independently parses `magic.py`'s source
text and confirms all 18 blocks' literals match the config, which is what
covers the 16 specs that have no reference fit.

All 18 specs fit in 31 min wall clock, 10 parallel workers, all `ok`.

**Correction to an earlier read.** The second passes were initially thought not
to converge. They do. `lat_180X60_R20_70` terminates on `ftol` at 27,108
residual evaluations (~22 min at full CPU). The apparent non-convergence was
Windows Power Throttling starving the process to ~1.6% CPU — at that rate the
same fit needs ~23 hours. `progress.keep_hot()` opts the process out via
`SetProcessInformation(ProcessPowerThrottling)`. The deterministic `CAP_NFEV`
guard never bound on any second pass, so the baseline is `magic.py`'s natural
result, not a capped one.

Convergence varies enormously by spec: `lat_160X75_R20_70` converged in 739
residual evaluations, `lat_180X60_R20_70` needed 27,108. That spread tracks
Jacobian conditioning.

**Artifacts.** `outputs/baseline_params.parquet` (286 rows, long format),
`baseline_diagnostics.parquet` (18), `baseline_param_uncertainty.parquet`
(276). No RMSE or R-squared is reported; `cost` and `optimality` are fit
diagnostics only.

**New tooling.** `fit_pipeline.py` (config + runners), `run_spec_worker.py`,
`run_baseline.py` (scheduler + assembly), `audit_literals.py` (source-text
drift check), `verify_acceptance.py` (bitwise gate), `progress.py`
(instrumentation, evaluation cap, power-throttling opt-out),
`capture_reference.py`, `comment_out_live_blocks.py`.

## 2026-09-14 — MX fitted; the PINN question for moments answered; pressure found

Owner authorised fixing the moment code as needed and asked for least squares
first, checking whether parameters vary between geometries before reaching for
a PINN. Answer for MX: **no PINN needed**, and the reason is not what was
expected.

**`fit_MX` is linear in its three parameters**, so there is no seed, no
iteration and no convergence question — `np.linalg.lstsq` gives the global
optimum and an exact covariance. `cond(A)` is 87-127 across all specs.

**MX covers all 6 tires, not the 4 that MZ is limited to.** `fit_MX` needs
`gy_params` only through `F_y = Y * G_y`, and on cornering data `SL` is
identically 0, where `G_y ≡ 1` and `S_vgy ≡ 0` — verified at `0.000e+00` for
every fitted tire, and algebraically true since `u = B*(s + S_h)` reduces to
`u0` at `s = 0`. So MX on pure-slip data needs only `lat_params`, and that
includes the two cornering-only `160X75` specs — the tire the car runs.

**Held-out MX error, GroupKFold by segment, as % of p95|MX|:**

| tire | 3-param | + pressure terms |
|---|---|---|
| 160X75_R20_70 | 10.3% | 8.6% |
| 160X75_R20_80 | 10.0% | 8.1% |
| 205X70_R20_70 | 9.2% | 6.3% |
| 205X70_R20_80 | 9.7% | 5.5% |
| 180X60_R20_60 | 10.9% | 10.8% |
| 180X60_R20_70 | 10.6% | 10.0% |
| **mean** | **10.1%** | **8.2%** |

**Why no PINN.** Fitting per (tire, pressure bin) gives a full 6x4 grid, all 24
cells conditioned 89-127. `QSX3` falls monotonically with pressure in all six
tires (~0.069 at 8 psi to ~0.044 at 14 psi); `QSX2` rises monotonically in all
six. Spread across pressure vs across tire: `QSX3` 1.77 (pressure dominates),
`QSX1` 0.80, `QSX2` 0.52 (geometry dominates). The variation is real, but it is
smooth, monotone and one-dimensional — a linear pressure term in the physics
captures it, which is what MF 6.x already does. `QSX3p` came out negative in all
six tires (-0.034 to -0.052) and `QSX2p` positive in all six. A network over 24
cells with three outputs would fit noise.

The residual between-tire variation is genuine but is not monotone in diameter
or in width, so with 3 sizes it is not learnable as a geometry trend — the same
conclusion already reached for the force families.

**A first read was wrong and is corrected here.** A single pooled fit gave
significance ratios of 16-108 sigma, which assumed iid residuals across ~90k
autocorrelated rig samples. Re-done with the segment as the unit, the honest
ratios are 2.2-5.0. Per-segment fitting is itself the wrong unit for MX: a
segment is load-sorted, so `F_z` is nearly constant inside it and the `QSX1` /
`QSX3` columns go collinear. MX is only identifiable pooled across loads.

**Incidental finding, larger than the moment work.** Every force spec pools
**6-9 distinct inflation pressures** into one parameter set — `P` spans roughly
45-101 kPa, a 2x range, and no fit reads the channel. `corr(P, F_z)` across 429
segments is +0.028, so this is an independent variable, not a disguised load
effect. The existing lateral / longitudinal / G_x / G_y residuals therefore
contain unmodelled pressure variance. This raises pressure from "check whether
it varies" to the most promising accuracy work available.

`P` also shows the same channel-gating defect as `SL`: some files record
`P = 0.0`. Filtered with `P > 1.0` throughout.

**Scripts.** `analysis/mx_probe.py` (closed-form fit, all tires),
`analysis/mx_variance.py` (variance components, segment as unit),
`analysis/mx_pressure.py` (tire x pressure grid, load confound check),
`analysis/mx_holdout.py` (GroupKFold held-out, with and without pressure).

**Still open.** MZ is untouched and is the hard half: 9 params per segment then
36 Q-params, with `np.sign()` in both `alpha_t` and `alpha_r`. MZ could also
reach all 6 tires if `S_arm` is fixed at 0 for the cornering-only specs — |FX|
there is only 3-4% of |FY|, so the `S_arm * F_x` term contributes little. That
is a modelling choice for the owner, not one to take unilaterally.

There is no `MY` channel in any file (confirmed by inspection of both
`cornering_SI` and `straight_SI`: `MX` and `MZ` present, `MY` absent). `fit_MY`
stays dead.

## 2026-09-14 — MX shipped; MZ blocked on a physics decision

### MX: done

`magic.fit_MX` **raised for all 6 tires** before this. It accumulated residuals
with `np.vstack` over arrays already `.squeeze()`d to 1-D, so vstack treated
them as rows and demanded equal segment lengths (they run 1037-1049). The
second passes escape this because they stack un-squeezed `(n,1)` columns. Now
`np.concatenate`. `fit_MY` given the same fix for consistency; it stays dead.

Shipped as `tire_predict.overturning_moment()`, all 6 tires, with an optional
`pressure_kpa`. Held-out 10.1% mean without pressure, 8.2% with. The v1 API is
unchanged — this is a new function, so nothing the team wrote needs touching.

Pipeline now carries 30 specs: the original 18, plus `MX_*` (canonical, 3
params, exactly `fit_MX`) and `MXP_*` (pressure-extended, 6 params, an
extension held outside `magic.py` pending the owner's review).

`verify_mx.py` is the gate that makes the closed-form solve legitimate: per
tire, `magic.fit_MX`'s own residual at our solution matches the linear system
(~1e-14), and `least_squares` driven by `magic.fit_MX` from a neutral seed
reaches the same parameters (~1e-13). All 6 pass.

### MZ: runs, but B_t is not identifiable

The first pass (`first_pass_MX`, which despite its name fits MZ) now runs, and
the invented seeds land in the right basin — `D_t` comes out 0.022-0.064 m,
mean ~0.043 m, a physically plausible pneumatic trail, not at a bound.

Two findings, both measured on `205X70_R20_70`, 12 segments:

**`S_arm` carries no information on pure-slip data.** Fixing it at 0 moves the
error from 23.6% to 23.9%, i.e. nothing. That is expected: `SL` is identically
0 on cornering data and |FX| is only 3-4% of |FY|, so `S_arm * F_x` has nothing
to fit. Freeing it just sends it to a bound (8 of 12 segments). Dropping it also
removes MZ's **only** dependence on `long_params` and `gx_params` on this data,
which is what would let MZ cover all 6 tires instead of the 4 with
straight-line runs.

**`B_t` chases whatever bound it is given.** With `S_arm` fixed and the shape
bounds widened:

| B_t upper bound | error | B_t mean | B_t range |
|---|---|---|---|
| 200 | 13.0% | 180 | 5 - 200 |
| 1,000 | 16.1% | 794 | 217 - 1,000 |
| 5,000 | 12.8% | 2,397 | 158 - 5,000 |

Two orders of magnitude of `B_t` for a flat error. `B_t` enters as
`arctan(B_t * alpha_t)`, which saturates, so it is only identifiable if the data
resolves the low-slip region where `B_t` sets the initial slope of the trail
curve. It does not.

**Choosing a bound here would be choosing a parameter value, not measuring
one**, so MZ stops here rather than shipping a fabricated number. Widening the
original bounds was worth it regardless: 23.6% to 13.0%, with the at-bound
count dropping from 7 parameters to 1.

Options for the owner, in preference order:
1. Tie `B_t` to the lateral stiffness rather than fitting it free, which is
   standard MF practice and would make the trail curve identifiable.
2. Fix `B_t` at a stated value and document the fit as conditional on it.
3. Accept ~13% with `B_t` pinned at a bound, labelled non-identified.

`analysis/mz_identifiability.py` reproduces the table.

### The acceptance gate is stale, and has been since 2026-09-09

`verify_acceptance.py` fails, and **not because of anything in this work.** Its
reference was captured from the ORIGINAL `magic.py` in August. Since then
William's September file appends tire diameter to the pure-slip vectors, so the
reference lateral vector is 23 long against the current 24 — a structural
mismatch, not drift. The 14 authorised fixes and the `SL == 0` filter also move
fitted values.

Confirmed not a regression: `HEAD`'s `magic.py` already produced 24 elements
before this work, and this work's `magic.py` diff is two hunks inside `fit_MX`
and `fit_MY`, which no force fit calls. The gate's message now says this instead
of "a literal drifted".

The live guard is `audit_literals.py`, which parses `magic.py`'s source text for
all 18 blocks, needs no stored artifact, and passes. Recapturing the reference
needs the two live blocks un-commented and ~25 minutes; worth doing but it
guards less than the audit does.

### Also

`export_params.py` now generates the team-facing CSVs from the parquet. They
were previously produced by a hand-run scratch script, so the files the team was
sent could not be reproduced.

## 2026-09-15 — MZ first pass: the sensitivity study

Owner's direction, 2026-09-14: "you can neglect FX for the tires with no data,
the point of this first pass is to do a sensitivity study anyways. Into the
future it should be reintroduced once a PINN is utilized."

Implemented exactly to that scope. F_x is neglected **only** for the two
`160X75` specs, which have no longitudinal or G_x fit; the other four keep
`S_arm` free because they have the data. 429 segments across all 6 tires.

**F_x independence is exact, not approximate.** With `S_arm = 0` the residual
must not depend on which long/gx vectors are passed in (they are still needed
because `first_pass_MX` computes G_x unconditionally). Fitting with two
different donor tires' vectors gives bit-identical residuals, `max|delta| =
0.0e+00`, for both tires. So MZ genuinely needs no straight-line data for those
specs, which is what puts MZ on all 6 tires rather than 4.

**Fit diagnostics, NOT a performance result.** These are in-sample per-segment
residuals. MZ has no held-out number yet, because the thing that would
generalise is the second pass, which is not run.

| tire | segments | rmse | % of p95 abs MZ |
|---|---|---|---|
| 160X75_R20_70 | 90 | 5.93 Nm | 13.3% (F_x neglected) |
| 160X75_R20_80 | 84 | 6.01 Nm | 14.5% (F_x neglected) |
| 205X70_R20_70 | 51 | 8.51 Nm | 13.7% |
| 205X70_R20_80 | 43 | 8.45 Nm | 14.0% |
| 180X60_R20_60 | 76 | 7.57 Nm | 16.2% |
| 180X60_R20_70 | 85 | 7.47 Nm | 16.8% |

**Pneumatic trail is physically sane, which is the result that matters most.**
`D_t` medians run 0.030-0.042 m across tires, never at a bound in any of the 429
segments. A real FSAE pneumatic trail is a few centimetres. The invented seeds
are therefore in the right basin, and the model is fitting the physics it is
supposed to.

**Sensitivity ranking**, median of `||dr/dtheta_j|| * |theta_j| / ||r||` over all
429 segments — how much the residual moves for a proportional change in each
parameter:

| rank | param | sensitivity | at bound |
|---|---|---|---|
| 1 | `E_t` | 82.3 | 1% |
| 2 | `C_t` | 36.0 | 0% |
| 3 | `B_t` | 4.05 | **51%** |
| 4 | `D_t` | 2.56 | 0% |
| 5 | `D_r` | 1.88 | 0% |
| 6 | `C_r` | 1.45 | 8% |
| 7 | `S_arm` | 0.44 | 32% |
| 8 | `B_r` | 0.35 | 2% |
| 9 | `S_ht` | 0.29 | 2% |

So the trail shape terms (`E_t`, `C_t`) dominate by one to two orders of
magnitude; the residual-torque terms (`B_r`, `C_r`) and the shifts (`S_ht`,
`S_arm`) are the weakest. If the second pass needs parameters reduced, the
bottom three are where to cut.

**Refinement of the earlier `B_t` claim.** The Jacobian comes out full rank in
400 of 429 segments (rank-deficient in 29), median condition 2.67e+05, p90
2.27e+07. So `B_t` is not literally unidentifiable in the local sense — the
residual does respond to it, ranked 3rd. The operative problem is different and
still holds: **`B_t` sits at its upper bound in 51% of segments** (per tire:
32-67%), and the earlier bound sweep showed it tracking the cap from 180 to
2,397 with the error flat at 13-16%. The optimum wants to be outside any bound
set for it, so its value is chosen by the bound rather than measured. Full rank
evaluated at a boundary-held point is weak evidence against that, not strong.

Conclusion unchanged for shipping purposes: MZ parameters stay conditional on a
stated `B_t` bound and are not presented as measured, pending the owner's
choice. Preferred option remains tying `B_t` to the lateral stiffness.

`analysis/mz_first_pass.py` writes `outputs/mz_first_pass.parquet` (429 rows,
per-segment parameters, sensitivities, at-bound flags, Jacobian diagnostics).

**Process note.** Two launch failures preceded this run, both mine and neither
in the analysis: piping through `grep | tail` (tail cannot emit until stdin
closes, so backgrounding it discarded everything), then `nohup ... &` (the
process dies with the tool's shell). The script also now calls
`progress.keep_hot()`, since ~430 unattended fits is exactly the EcoQoS
throttling case recorded above.

## 2026-09-16 — MZ second pass: 5 of the 36 Q-parameters are dead code

Ran the low-level -> high-level step as directed, 4 tires x 3 seeds in parallel
on 12 cores. All 12 jobs converged. Two clean results, neither of them the one
expected.

**1. Multi-start buys nothing. P4 is answered, negatively.**

Seed spread in final cost, over scale factors 0.5 / 1.0 / 2.0:

| tire | cost | spread |
|---|---|---|
| 180X60_R20_60 | 9.199186e+07 | 1e-13 % |
| 180X60_R20_70 | 8.283199e+07 | 7e-12 % |
| 205X70_R20_70 | 1.319309e+08 | 9e-12 % |
| 205X70_R20_80 | 6.604388e+07 | 1e-13 % |

Every seed lands on the same optimum to 12 significant figures. So the flat
regions noted for the force second passes are not multiple basins — there is one
basin and the solver finds it. Do not spend more compute on multi-start for this
family. `nfev` to get there varied wildly though (21 to 283, and up to 12,799 on
some seeds), so cost is not predictable from the seed even though the answer is.

**2. `QDZ5`, `QBZ4`, `QBZ7`, `QBZ8` and `QBZ11` are never used.**

Every tire came back `jac_rank = 31/36` with `jac_cond = inf`. That is exact and
identical across all four, which is the signature of structural rank deficiency
rather than weak data. Parsing `second_pass_MZ`'s body confirms it: those five
are unpacked from `x` and then never referenced anywhere in the residual.
36 declared - 5 dead = 31, matching the observed rank exactly.

So the optimiser has been carrying five parameters with literally zero effect on
the residual. Same class of defect as the dead `x[8]` in `first_pass_MX` found on
2026-09-09. They come out as `0.0` in the fitted output because the seed left
them at zero, which is at least harmless and honest, but they are not fitted
values and must not be read as such.

Which rows use which: the `D_t` row uses `QDZ1-4`, the `D_r` row `QDZ6-11` --
`QDZ5` falls in the gap. The `B_t` row uses `QBZ1,2,3,5,6` and the `B_r` row
`QBZ9,10` -- `QBZ4,7,8,11` are the gap. Whether these are meant to be wired in
(MF 5.2 does have terms for them) or deleted is the owner's call. Until then the
effective parameter count for MZ is **31, not 36**.

`jac_cond = inf` is therefore expected and is not evidence about `B_t`.

**Still carried forward:** `B_t` remains set by its bound in 51% of the
low-level segments, so `QBZ1/2/3/5/6` inherit that. These Q-parameters stay
conditional on that bound.

Artifacts: `outputs/mz_second_pass.parquet` (best per tire),
`mz_second_pass_allseeds.parquet` (all 12), `outputs/specs/MZ_<tire>.npy`.

**Process note.** Two mistakes of mine worth not repeating. First, the script
bound `least_squares` via `from scipy.optimize import ...` at module top, before
`progress.install()` patched `scipy.optimize.least_squares`, so no heartbeat
printed for 23 minutes and I wrongly inferred the run was ~100x slower than it
was. Measured directly, a residual evaluation is 0.058 s. Install the patch
before binding the name, and call through the module attribute. Second, results
were only written after all 12 jobs finished, so a shutdown mid-run would have
discarded every completed job -- the log carries cost and rank but not the
parameters. Long parallel runs need per-job checkpointing.

## 2026-09-21 — Longitudinal for the 160X75: why no estimator beats pooling

Two bugs and one settled question.

### The pooled fallback was returning nonsense (fixed)

`POOLED` holds BARE parameter vectors with no trailing diameter/`F_z0`, but
`_core` reads `F_z0` off the end of a pure-slip vector. So it was treating the
last PARAMETER as the nominal load -- `PVX2`, about 0.0075 -- giving
`df_z = (F_z - 0.0075)/0.0075`. `longitudinal_force(800 N)` returned
**640,013 N at mu 800**, flat across every slip ratio. Lateral was wrong the
same way. The G families were never affected, since `_core` returns `None` for
their `F_z0`.

This was the only path to longitudinal forces for the two `160X75` specs, which
have no straight-line data -- so the single number the team most needed was the
one that was broken. `_resolve` now appends a real nominal load, using the
tire's OWN `F_z0` and diameter from its lateral fit when the tire is known, and
the across-tire means (`POOLED_GEOMETRY`) only for a genuinely unknown tire.

### Geometry cannot estimate longitudinal for this tire

`16.0X7.5-10` is **outside the training range on both axes** -- diameter 16.0
against 18.0-20.5, section width 7.5 against 6.0-7.0 -- so a
linear-in-geometry model extrapolates. It returns `PDX1 = -0.928`, a negative
peak friction coefficient, with 11 of 14 parameters disagreeing with pooled by
up to 36x. Same failure that scored 822 N on lateral.

### Cross-family transfer: the right idea, and it still does not pay

Geometry is a weak predictor, but the `160X75` specs DO have lateral fits --
same rubber, same casing, same session. Peak longitudinal and lateral mu are
physically tied in a way diameter and width are not. Four tires have both
families, so the mapping is learnable and scorable by leave-one-tire-out in
force space on the held-out tire's own straight-line data.

Held-out force RMSE (N):

| held out | oracle | pooled | mu_ratio | ridge |
|---|---|---|---|---|
| 205X70_R20_70 | 162.1 | 172.1 | 175.5 | 166.5 |
| 205X70_R20_80 | 182.1 | 195.9 | 183.5 | 191.7 |
| 180X60_R20_60 | 213.5 | 234.4 | 220.0 | 244.6 |
| 180X60_R20_70 | 173.5 | 177.7 | 197.0 | 223.9 |
| **mean** | **182.8** | **195.0** | **194.0** | **206.7** |

`mu_ratio` beats pooling by **0.5%**, and wins on two tires while losing on two
-- noise, not signal. `ridge` is 6% worse. The `oracle` -- the tire's own fitted
vector, in-sample and therefore not achievable -- is only **6.3%** below pooled.

**That 6.3% ceiling is the whole finding.** Even a perfect per-tire estimator
buys 6.3%, and nothing gets near it.

### Why, in one number

Longitudinal peak mu across the four measured tires: 2.296, 2.286, 2.393,
2.295. Mean 2.318, **spread 2.2%**. The longitudinal fit error is **6.1-7.9%**.

**The between-tire variation is smaller than the within-fit error.** There is
less signal between tires than noise inside each one, so no estimator --
geometry, cross-family, neural or otherwise -- can reliably recover per-tire
longitudinal values from this dataset. Pooling is not a compromise here; it is
close to optimal.

This also reframes the earlier "geometry does not generalise" result. It was
read as a data-spread problem (6 tires, 3 sizes). For longitudinal it is more
fundamental: the tires genuinely are nearly identical longitudinally, so there
is little to predict. More tire sizes would not fix that, though it would still
help lateral and G_y.

All three estimates for the `160X75` land within 2% of each other and inside
the measured range (predicted peak mu 2.27-2.32 against measured 2.29-2.39), so
the choice among them barely matters. Ship `pooled`.

Artifacts: `cross_family.py`, `predict_longitudinal.py`,
`outputs/longitudinal_params_all_tires.csv`, `outputs/specs/XF_long_*.npy`.
