"""Physics-constrained R20 moment heads driven by the frozen force models."""
from functools import lru_cache
from pathlib import Path

import numpy as np

import r20_hierarchical as rh
import r20_runtime as runtime

WEIGHTS = Path(__file__).with_name("r20_moment_weights.npz")
GEOMETRY_CENTER = np.array([18.5, 6.75, 11.5, 7.0])
GEOMETRY_SCALE = np.array([2.5, 1.0, 1.5, 1.0])
# Native coefficients, divided by a scale for numerical conditioning.
# Order is B_t, C_t, D_t, E_t, B_r (qBz10), D_r, S_Ht, and arm.
MZ_SCALE = np.array([
    15., 15., 15., 8., 100., 1., .14, .14, 4., 60.,
    1., 1., 1., 1., 12., .15, .16, .16, 1.8, 1.8, 18., 18.,
    .04, .04, .55, .55, .14, .10, 1.8, 1.8,
])
MZ_START = np.zeros(len(MZ_SCALE))
MZ_START[[0, 5, 6, 10, 15]] = [12. / MZ_SCALE[0], 1.3, .8, .3, .7]
MZ_ARM = slice(26, 30)
MX_BOOK_START = np.array([.042, .56, .955, 2.35, 1.25, .46, 0.])
MX_FEATURE_COUNT = 12
MZ_FEATURE_COUNT = 9
MX_Q_SCALE = (.035, .65, .06)


@lru_cache(maxsize=1)
def read_weights():
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        return dict(archive)


def force_context(geometry, tag, fz, angle, camber_deg, slip, *, force_model,
                  lambda_mu=1.0, force_weights=None, aligning=True):
    """Evaluate the force carriers and their stiffness for the moment equations."""
    fz, angle, camber_deg, slip, friction = np.broadcast_arrays(
        np.asarray(fz, dtype=float), angle, camber_deg, slip, lambda_mu)
    if np.any(~np.isfinite(fz) | (fz <= 0)):
        raise ValueError("moment heads require finite, positive compressive loads")
    alpha = np.tan(np.deg2rad(angle))
    camber = np.sin(np.deg2rad(camber_deg))
    conditions = (fz, alpha, camber, slip)

    def terms(family, mu=None, nominal=None):
        if force_model == "hierarchical":
            model = force_weights if force_weights is not None else runtime.load_model(force_model)
            coeff, _ = model._terms(family, geometry, conditions, False, mu,
                                    lambda_mu=friction)
            _, fz0 = model.parameters(family, geometry)
        else:
            weights = force_weights if force_weights is not None else runtime.load_model("nlls")
            p, fz0 = runtime.nlls_parameters(weights, family, tag)
            fz0 = fz0 if nominal is None else nominal
            coeff, _ = rh.sweep_terms(family, p, fz0, conditions, mu, lambda_mu=friction)
        return coeff, fz0

    lateral, fz0 = terms("lateral")
    fy = rh.sweep_force("lateral", lateral, conditions)
    fx = np.zeros_like(fy)
    offset = np.zeros_like(fy)
    equivalent_slip = np.zeros_like(fy)
    by, cy, dy, _, shy, svy = lateral
    ky = by * cy * dy
    # Same-sign epsilon follows (4.E39). Pure side slip uses (4.E31–36).
    ky_prime = ky + np.copysign(1e-8, ky)
    has_slip = slip != 0
    if np.any(has_slip):
        gy, _ = terms("gy", dy / fz, fz0)
        offset = gy[-1]
        fy = np.where(has_slip, rh.sweep_force("gy", gy, conditions, fy), fy)
        if aligning:
            longitudinal, fz0_x = terms("longitudinal")
            gx, _ = terms("gx", nominal=fz0_x)
            fx = np.where(has_slip, rh.sweep_force(
                "gx", gx, conditions, rh.sweep_force("longitudinal", longitudinal, conditions)),
                0.0)
            kx = longitudinal[0] * longitudinal[1] * longitudinal[2]
            equivalent_slip = kx / ky_prime * slip
    shift = shy + svy / ky_prime
    load = np.tanh((fz / fz0 - 1) / 0.65)
    inclination = np.tanh(camber / 0.07)
    radius = float(geometry[0]) * .0127
    geom = np.tanh((geometry - GEOMETRY_CENTER) / GEOMETRY_SCALE)
    one = np.ones_like(load)
    # Mz head inputs depend on load, camber and the magnitude of slip ratio.
    # Signed slip angle and the force carriers stay in the physical equations.
    features = np.stack(np.broadcast_arrays(
        one, load, inclination, load * inclination, load ** 2, inclination ** 2,
        *geom, np.tanh(np.abs(slip) / .12), np.tanh((fy / fz0) ** 2),
        np.tanh((fx / fz0) ** 2)), axis=-1)
    return dict(fz=fz, alpha=alpha, camber=camber, slip=slip, fy=fy, fx=fx,
                equivalent_slip=equivalent_slip, shift=shift, radial_load=radius * fz,
                fy_normalized=fy / fz0, fy_trail=fy - offset,
                load_ratio=fz / fz0, by_cy=by * cy, friction=friction,
                features=features,
                slip_blend=np.tanh(np.abs(slip) / .015))


def head(features, weights, xp):
    hidden = xp.tanh(features @ weights["input"] + weights["bias"])
    return xp.tanh(hidden @ weights["output"])


def mx_value(context, base, weights=None, xp=np):
    scale = xp.asarray(MX_Q_SCALE, dtype=base.dtype)
    q = (base[:, 0] + context["slip_blend"][..., None] * base[:, 1]) * scale
    if weights is not None:
        # QSX corrections from geometry, operating load, camber and slip.
        features = xp.concatenate((context["features"][..., :11],
                                   context["slip_blend"][..., None]), axis=-1)
        q = q + head(features, weights, xp) * scale
    q1, q2, q3 = xp.moveaxis(q, -1, 0)
    return context["radial_load"] * (q1 - q2 * context["camber"]
                                     + q3 * context["fy_normalized"])


def mx_pacejka(context, q):
    """Equations (4.122–124), with an optional linear camber term."""
    q1, q2, q3, q4, q5, q6, camber = q
    fy = context["fy_normalized"]
    load_angle = np.arctan(q4 * context["load_ratio"])
    y1_over_radius = q1 * fy
    y2_over_radius = -q2 * np.cos(q3 * load_angle ** 2) * np.sin(q5 * np.arctan(q6 * fy))
    return -context["radial_load"] * (y1_over_radius + y2_over_radius
                                      + camber * context["camber"])


def mz_value(context, base, weights=None, xp=np):
    """Forward-rolling (4.E31–47, 4.E71–78), with turn-slip factors at one."""
    q = base
    if weights is not None:
        features = xp.concatenate((context["features"][..., :6],
                                   context["features"][..., 10:]), axis=-1)
        q = q + .35 * head(features, weights, xp)
    q = xp.moveaxis(q * xp.asarray(MZ_SCALE, dtype=base.dtype), -1, 0)
    (qb1, qb2, qb3, qb5, qb6, ct, qd1, qd2, qd3, qd4,
     qe1, qe2, qe3, qe4, qe5, qb10, qd6, qd7, qd8, qd9, qd10, qd11,
     qh1, qh2, qh3, qh4, qs1, qs2, qs3, qs4) = q

    df = context["load_ratio"] - 1
    df2 = df ** 2
    g = context["camber"]
    absg = xp.abs(g)
    alpha = context["alpha"]
    fx, fy = context["fx"], context["fy_normalized"]
    friction = context["friction"]
    radial_load = context["radial_load"]
    radius = radial_load / context["fz"]
    cos_alpha = 1 / xp.sqrt(1 + alpha ** 2)

    alpha_t = alpha + qh1 + qh2 * df + (qh3 + qh4 * df) * g
    alpha_r = alpha + context["shift"]
    s = context["equivalent_slip"]

    def equivalent(angle):
        # Separate the discrete zero before sqrt to keep neural gradients finite.
        norm2 = angle ** 2 + s ** 2
        norm = xp.sqrt(xp.where(norm2 == 0, 1.0, norm2))
        return xp.sign(angle) * norm

    # qBz9 = 0 is Pacejka's preferred setting in (4.E45).
    mu = xp.maximum(friction, xp.asarray(1e-8, dtype=base.dtype))
    bt = xp.maximum((qb1 + qb2 * df + qb3 * df2) * (1 + qb5 * absg + qb6 * g ** 2)
                    / mu, xp.asarray(1e-8, dtype=base.dtype))
    ct = xp.maximum(ct, xp.asarray(1e-8, dtype=base.dtype))
    dt = radius * context["load_ratio"] * (qd1 + qd2 * df)
    dt = dt * (1 + qd3 * absg + qd4 * g ** 2)
    et = (qe1 + qe2 * df + qe3 * df2) * (1 + (qe4 + qe5 * g) * (2 / np.pi)
                                       * xp.arctan(bt * ct * alpha_t))
    et = xp.minimum(et, xp.asarray(1.0, dtype=base.dtype))
    dr = radial_load * ((qd6 + qd7 * df) + (qd8 + qd9 * df) * g
                        + (qd10 + qd11 * df) * g * absg) * cos_alpha * friction
    br = qb10 * context["by_cy"]
    arm = radius * (qs1 + qs2 * fy + (qs3 + qs4 * df) * g)

    u = bt * equivalent(alpha_t)
    trail = dt * xp.cos(ct * rh.atan_shape(u, et, xp)) * cos_alpha
    residual = dr * xp.cos(xp.arctan(br * equivalent(alpha_r)))
    return -trail * context["fy_trail"] + residual + arm * fx


def predict(family, fz, alpha, camber, slip, tire, geometry, lambda_mu=1.0, *, model=None):
    geometry, tag = runtime.target(tire, geometry, "hierarchical")
    weights = {k.split("/", 1)[1]: v for k, v in read_weights().items()
               if k.startswith(family + "/")}
    load = np.asarray(fz, dtype=float)
    lifted = load == 0
    context = force_context(geometry, tag, np.where(lifted, 1.0, load), alpha, camber, slip,
                            force_model="hierarchical", lambda_mu=lambda_mu,
                            aligning=family == "mz")
    calculate = mx_value if family == "mx" else mz_value
    if model in ("pacejka", "pacejka_camber"):
        value = mx_pacejka(context, weights[model])
    elif model == "nlls":
        key = f"nlls/{tag}"
        has_straight = f"long_{tag}" in runtime.load_model("nlls")
        if key not in weights or (not has_straight and np.any(np.asarray(slip) != 0)):
            raise ValueError("direct Mz requires a calibrated geometry and slip regime")
        value = mz_value(context, weights[key])
    else:
        value = (calculate(context, weights["pooled_base"]) if model == "pooled"
                 else calculate(context, weights["base"], weights))
    return np.where(lifted, 0.0, value)[()]
