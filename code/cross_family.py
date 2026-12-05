"""Predict LONGITUDINAL parameters from LATERAL parameters, not from geometry.

Why this and not the geometry network. Geometry does not carry: leave-one-tire-
out gave null 194 N / linear 190 N / mlp 201 N on longitudinal, and for the
16.0X7.5-10 it is worse than useless because that tire is outside the training
range on both axes (diameter 16.0 vs 18.0-20.5, width 7.5 vs 6.0-7.0) -- the
linear model returns PDX1 = -0.928, a negative friction coefficient.

But the two 16.0X7.5-10 specs DO have lateral fits. Same rubber, same casing,
same test session. Peak longitudinal mu and peak lateral mu are physically tied
in a way diameter and width are not, so lateral parameters are a far stronger
predictor of longitudinal ones than geometry is.

Four tires have BOTH families, so the mapping can be learned on those and
scored honestly by leave-one-tire-out, in FORCE space on the held-out tire's
own straight-line data.

Estimators, all scored the same way:

  pooled    mean of the training tires' longitudinal vectors. Ignores the
            held-out tire entirely. This is what ships today.
  mu_ratio  pooled, then scale the peak-friction terms by how far this tire's
            LATERAL peak mu sits from the training mean. One free number,
            physically motivated: a grippier tire laterally is grippier
            longitudinally.
  ridge     ridge regression from a few lateral parameters to all 14
            longitudinal ones. More flexible, far more able to overfit 3
            training points.
  oracle    the tire's OWN fitted longitudinal vector. Not achievable, it is
            the floor that says how much room any estimator has.

  python cross_family.py
"""
import numpy as np

import fit_pipeline as fp
import tire_predict as tp

BOTH = ("205X70_R20_70", "205X70_R20_80", "180X60_R20_60", "180X60_R20_70")
TARGETS = ("160X75_R20_70", "160X75_R20_80")
NL = fp.N_FITTED["longitudinal"]
NAMES = fp.PARAM_NAMES["longitudinal"]

# Peak-friction terms in the longitudinal vector: mu_x = PDX1 + PDX2 * df_z.
MU_IDX = [NAMES.index("PDX1"), NAMES.index("PDX2")]
# Lateral peak friction: mu_y = (PDY1 + PDY2*df_z) / (1 + PDY3*gamma^2).
PDY1 = fp.PARAM_NAMES["lateral"].index("PDY1")


def lat_vec(tire):
    return np.asarray(tp.PER_TIRE["lat_" + tire], dtype=float)


def long_vec(tire):
    return np.asarray(tp.PER_TIRE["long_" + tire], dtype=float)


def long_cases(tire):
    return fp.build_cases_straight(fp.ALL_SPECS["long_" + tire].case_files,
                                   lambda m: m < fp.LONG_SA_MAX)


def force_rmse(tire, params14, F_z0):
    """RMSE of predicted F_x against measured FX on this tire's own data."""
    se, n, peak = 0.0, 0, []
    for c in long_cases(tire):
        F_z = -np.asarray(c["FZ"]).ravel()
        s = np.asarray(c["SL"]).ravel()
        FX = np.asarray(c["FX"]).ravel()
        keep = s != 0.0                      # the gated-to-zero channel defect
        if keep.sum() == 0:
            continue
        pred, _ = tp._tm_long(F_z[keep], s[keep], params14, F_z0)
        r = pred - FX[keep]
        se += float(r @ r)
        n += int(keep.sum())
        peak.append(np.percentile(np.abs(FX[keep]), 95))
    return np.sqrt(se / n), float(np.mean(peak))


# ---- estimators ----------------------------------------------------------

def est_pooled(train, _h):
    return np.mean([long_vec(t)[:NL] for t in train], axis=0)


def est_mu_ratio(train, h):
    base = est_pooled(train, h)
    mu_train = np.mean([lat_vec(t)[PDY1] for t in train])
    ratio = lat_vec(h)[PDY1] / mu_train
    out = base.copy()
    out[MU_IDX] = out[MU_IDX] * ratio
    return out


def est_ridge(train, h, lam=1.0):
    # A few lateral parameters as features, standardised, with an intercept.
    feat = [PDY1,
            fp.PARAM_NAMES["lateral"].index("PDY2"),
            fp.PARAM_NAMES["lateral"].index("PCY1"),
            fp.PARAM_NAMES["lateral"].index("PKY1")]
    X = np.array([[lat_vec(t)[i] for i in feat] for t in train], dtype=float)
    Y = np.array([long_vec(t)[:NL] for t in train], dtype=float)
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xs = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    ym = Y.mean(0)
    I = np.eye(Xs.shape[1]); I[0, 0] = 0.0          # do not penalise intercept
    W = np.linalg.solve(Xs.T @ Xs + lam * I, Xs.T @ (Y - ym))
    xh = np.concatenate([[1.0], (np.array([lat_vec(h)[i] for i in feat]) - mu) / sd])
    return ym + xh @ W


ESTIMATORS = (("pooled", est_pooled), ("mu_ratio", est_mu_ratio),
              ("ridge", est_ridge))


def main():
    print("LEAVE-ONE-TIRE-OUT on the 4 tires with both families")
    print("held-out force RMSE on that tire's own straight-line data\n")
    print("%-16s %9s %10s %10s %10s %8s"
          % ("held out", "oracle", "pooled", "mu_ratio", "ridge", "p95|FX|"))
    print("-" * 70)

    acc = {n: [] for n, _ in ESTIMATORS}
    acc["oracle"] = []
    for h in BOTH:
        train = [t for t in BOTH if t != h]
        F_z0 = long_vec(h)[-1]
        row, scale = {}, None
        r, scale = force_rmse(h, long_vec(h)[:NL], F_z0)
        row["oracle"] = r
        for name, fn in ESTIMATORS:
            r, _ = force_rmse(h, fn(train, h), F_z0)
            row[name] = r
        for k in row:
            acc[k].append(row[k])
        print("%-16s %9.1f %10.1f %10.1f %10.1f %8.0f"
              % (h, row["oracle"], row["pooled"], row["mu_ratio"],
                 row["ridge"], scale))

    print("-" * 70)
    print("%-16s %9.1f %10.1f %10.1f %10.1f"
          % ("MEAN", np.mean(acc["oracle"]), np.mean(acc["pooled"]),
             np.mean(acc["mu_ratio"]), np.mean(acc["ridge"])))

    best = min(("pooled", "mu_ratio", "ridge"), key=lambda k: np.mean(acc[k]))
    gain = 100 * (np.mean(acc["pooled"]) - np.mean(acc[best])) / np.mean(acc["pooled"])
    print("\nbest estimator: %s" % best)
    print("improvement over pooled: %.1f%%" % gain)
    print("oracle (own fit) is %.1f%% below pooled, so that is the ceiling"
          % (100 * (np.mean(acc["pooled"]) - np.mean(acc["oracle"]))
             / np.mean(acc["pooled"])))

    print("\n" + "=" * 70)
    print("APPLIED TO THE TWO 16.0X7.5-10 SPECS (no longitudinal data)")
    print("=" * 70)
    for tgt in TARGETS:
        lat = lat_vec(tgt)
        ratio = lat[PDY1] / np.mean([lat_vec(t)[PDY1] for t in BOTH])
        print("\n%s   lateral PDY1 %.4f -> mu ratio %.4f"
              % (tgt, lat[PDY1], ratio))
        for name, fn in ESTIMATORS:
            v = fn(list(BOTH), tgt)
            full = np.hstack((v, lat[-2], lat[-1]))
            np.save("outputs/specs/XF_long_%s_%s.npy" % (tgt, name), full)
            sl = np.linspace(0, 0.35, 600)
            fx, _ = tp._tm_long(np.full_like(sl, 800.0), sl, v, lat[-1])
            i = int(np.argmax(np.abs(fx)))
            print("   %-9s PDX1 %8.4f   peak mu %.3f at SL %.3f"
                  % (name, v[0], abs(fx[i]) / 800.0, sl[i]))

    print("\nmeasured tires for reference, peak mu at F_z=800:")
    for t in BOTH:
        sl = np.linspace(0, 0.35, 600)
        fx, _ = tp._tm_long(np.full_like(sl, 800.0), sl, long_vec(t)[:NL],
                            long_vec(t)[-1])
        i = int(np.argmax(np.abs(fx)))
        print("   %-16s mu %.3f" % (t, abs(fx[i]) / 800.0))


if __name__ == "__main__":
    main()
