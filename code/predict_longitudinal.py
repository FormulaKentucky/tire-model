"""URGENT: longitudinal parameters for the two 16.0X7.5-10 specs.

Those two tires have NO straight-line data, so they have no longitudinal fit.
This estimates their 14 P-parameters from the four tires that do.

Three estimators, all reported so the trade-off is visible:

  pooled    a single NLLS fit over all four tires' data pooled. Ignores
            geometry entirely. This is the "null model".
  mean      the mean of the four fitted parameter vectors.
  linear    least squares in geometry, per parameter.

WHICH TO USE, and why this is not a formality:

Leave-one-tire-out on the longitudinal family measured held-out RMSE of
  null 194 N,  linear 190 N,  mlp 201 N.
Geometry buys ~2% over ignoring geometry, and the MLP is worse than both. With
four training tires spanning two sizes there is not enough spread to learn a
size trend.

Worse, 16.0X7.5-10 is OUTSIDE the training range on both axes:
  overall diameter  training 18.0 and 20.5   ->  target 16.0  (below both)
  section width     training  6.0 and  7.0   ->  target  7.5  (above both)
So the linear model EXTRAPOLATES rather than interpolates, which is where
linear-in-geometry models fail worst -- on lateral the same model scored 822 N
against the null's 128 N for exactly this reason.

Recommendation: use `pooled`. Treat `linear` as a cross-check, and if the two
disagree sharply on a parameter, trust neither for that parameter.

  python predict_longitudinal.py
"""
import numpy as np

import dataset
import fit_pipeline as fp

FAMILY = "longitudinal"
TARGETS = ("lat_160X75_R20_70", "lat_160X75_R20_80")   # geometry source
N = fp.N_FITTED[FAMILY]
NAMES = fp.PARAM_NAMES[FAMILY]


def fitted_specs():
    out = []
    for sid, spec in fp.ALL_SPECS.items():
        if spec.family != FAMILY:
            continue
        try:
            v = np.load("outputs/specs/%s.npy" % sid)
        except OSError:
            continue
        out.append((sid, spec, v))
    return out


def main():
    train = fitted_specs()
    print("training tires (have longitudinal data): %d" % len(train))
    X, Y, dia, fz0 = [], [], [], []
    for sid, spec, v in train:
        g = dataset.geometry_for_spec(spec)
        X.append(dataset.feature_vector(g))
        Y.append(v[:N])
        dia.append(v[-2])
        fz0.append(v[-1])
        print("   %-22s dia %.1f  width %.1f  rim %.1f/%.1f  F_z0 %.1f"
              % (sid, g["overall_dia_in"], g["section_width_in"],
                 g["rim_dia_in"], g["rim_width_in"], v[-1]))
    X = np.array(X)
    Y = np.array(Y)

    print("\ntarget tires (no longitudinal data):")
    T, tname = [], []
    for sid in TARGETS:
        spec = fp.ALL_SPECS[sid]
        g = dataset.geometry_for_spec(spec)
        T.append(dataset.feature_vector(g))
        tname.append(sid.replace("lat_", ""))
        print("   %-22s dia %.1f  width %.1f  rim %.1f/%.1f"
              % (sid, g["overall_dia_in"], g["section_width_in"],
                 g["rim_dia_in"], g["rim_width_in"]))
    T = np.array(T)

    # Extrapolation check, per feature.
    print("\nEXTRAPOLATION CHECK (is the target inside the training range?)")
    for j, f in enumerate(dataset.FEATURES):
        lo, hi = X[:, j].min(), X[:, j].max()
        for k, nm in enumerate(tname):
            v = T[k, j]
            inside = lo <= v <= hi
            print("   %-18s train [%.1f, %.1f]  %s = %.1f  %s"
                  % (f, lo, hi, nm, v, "inside" if inside else "OUTSIDE"))
        break_ = None
    print()

    # --- estimator 1: mean of the fitted vectors --------------------------
    mean_vec = Y.mean(axis=0)

    # --- estimator 2: linear in geometry ----------------------------------
    # 4 training points. Use only the two features that actually vary
    # meaningfully and keep an intercept: 3 coefficients from 4 points.
    use = [0, 1]                      # overall_dia_in, section_width_in
    A = np.column_stack([np.ones(len(X)), X[:, use]])
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    At = np.column_stack([np.ones(len(T)), T[:, use]])
    lin = At @ coef

    # --- estimator 3: pooled NLLS over all four tires ---------------------
    # Already computed by the null model and embedded in tire_predict.
    import tire_predict as tp
    pooled = np.asarray(tp.POOLED[FAMILY], dtype=float)[:N]

    print("=" * 78)
    print("LONGITUDINAL PARAMETERS for 16.0X7.5-10  (no measured data)")
    print("=" * 78)
    print("%-8s %14s %14s %14s %14s"
          % ("param", "pooled(REC)", "mean-of-4", "linear R20_70",
             "linear R20_80"))
    print("-" * 78)
    for i, nm in enumerate(NAMES[:N]):
        print("%-8s %14.6g %14.6g %14.6g %14.6g"
              % (nm, pooled[i], mean_vec[i], lin[0, i], lin[1, i]))

    # Disagreement flag: where linear departs wildly from pooled, distrust it.
    print("\nparameters where linear disagrees with pooled by >100%:")
    bad = []
    for i, nm in enumerate(NAMES[:N]):
        base = abs(pooled[i])
        if base > 1e-12:
            rel = abs(lin[0, i] - pooled[i]) / base
            if rel > 1.0:
                bad.append("%s (%.0fx)" % (nm, rel))
    print("   " + (", ".join(bad) if bad else "none"))

    # --- write ready-to-use vectors ---------------------------------------
    # Layout matches every other longitudinal vector: [14 params, dia, F_z0].
    # F_z0 is the lateral fit's own value for that tire, which is the right
    # nominal load for it; diameter is its true 16.0.
    out = {}
    for k, sid in enumerate(TARGETS):
        lat = np.load("outputs/specs/%s.npy" % sid)
        tag = tname[k]
        for label, vec in (("pooled", pooled), ("linear", lin[k]),
                           ("mean", mean_vec)):
            full = np.hstack((vec, lat[-2], lat[-1]))
            path = "outputs/specs/EST_long_%s_%s.npy" % (tag, label)
            np.save(path, full)
            out.setdefault(label, []).append(path)

    print("\nwrote ready-to-use vectors ([14 params, diameter, F_z0]):")
    for label in ("pooled", "linear", "mean"):
        for p in out[label]:
            print("   " + p)
    print("\nUse the 'pooled' ones unless you have a reason not to. They are")
    print("already what tire_predict returns for these tires with")
    print("allow_fallback=True.")


if __name__ == "__main__":
    main()
