"""R20 geometry features, checkpoint inference, and force prediction."""
from collections.abc import Mapping

import numpy as np

import tire_predict as tp

FAMILIES = ("lateral", "longitudinal", "gx", "gy")
CARRIER = {"gx": "longitudinal", "gy": "lateral"}
SCALE_IN = np.array([2.5, 1.5, 3.0, 1.0])
FEATURES = ("overall_diameter_in", "section_width_in", "rim_diameter_in", "rim_width_in")


def geometry_for_tag(tag):
    """Read diameter, section width, rim diameter and rim width from a spec ID."""
    size, compound, rim_width = tag.split("_")
    diameter, width = size.split("X")
    if compound != "R20":
        raise ValueError("expected an R20 spec ID")
    rim_diameter = {"160X75": 10.0, "180X60": 10.0, "205X70": 13.0}[size]
    return np.array([float(diameter) / 10, float(width) / 10,
                     rim_diameter, float(rim_width) / 10])


def checkpoint_params(weights, family, geometry):
    """Decode the original exported network, including its output affine."""
    def block(key):
        return weights[f"{family}/{key}"]

    x = (geometry - block("g_mu")) / block("g_sd")
    for layer in (0, 2, 4):
        x = block(f"net.{layer}.weight") @ x + block(f"net.{layer}.bias")
        if layer != 4:
            x = np.tanh(x)
    return block("mean") + block("spread") * x


def rbf_features(geometry, centers, scale=SCALE_IN):
    """Gaussian hidden units centered on measured configurations."""
    delta = (np.asarray(geometry)[..., None, :] - centers) / scale
    return np.exp(-0.5 * np.sum(delta ** 2, axis=-1))


def pure_force(family, params, fz0, conditions, lambda_mu=1.0):
    fz, alpha, camber, slip = conditions
    if family == "lateral":
        return tp._tm_lat(fz, alpha, camber, params, fz0, lambda_mu)[0]
    if family == "longitudinal":
        return tp._tm_long(fz, slip, params, fz0, lambda_mu)[0]
    raise ValueError(f"expected a pure-slip family, got {family!r}")


def carrier_terms(family, params, fz0, conditions, lambda_mu=1.0):
    fz, alpha, camber, slip = conditions
    if family == "gx":
        return tp._tm_long(fz, slip, params, fz0, lambda_mu)[0],
    if family == "gy":
        fy, _, mu_y = tp._tm_lat(fz, alpha, camber, params, fz0, lambda_mu)
        return fy, mu_y
    return ()


def force(family, params, fz0, conditions, carrier=(), lambda_mu=1.0):
    fz, alpha, camber, slip = conditions
    if family == "gx":
        return carrier[0] * tp._gx(fz, fz0, slip, alpha, camber, params)
    if family == "gy":
        gy, offset = tp._gy(fz, fz0, slip, alpha, camber, params, carrier[1])
        return carrier[0] * gy + offset
    return pure_force(family, params, fz0, conditions, lambda_mu)


class R20GeometryModel:
    """Evaluate a fitted R20 research model from geometry using only NumPy."""

    def __init__(self, path=None):
        if path is None:
            from r20_runtime import load_weights

            path = load_weights("rbf")
        if isinstance(path, Mapping):
            self.weights = dict(path)
        else:
            with np.load(path, allow_pickle=False) as weights:
                self.weights = dict(weights)
        self.kernel_scale = self.weights["kernel_scale_in"]
        if tuple(self.weights["feature_order"]) != FEATURES:
            raise ValueError("model feature order differs from the geometry API")

    def parameters(self, family, geometry, *, pooled=False):
        geometry = np.asarray(geometry, dtype=float)
        if geometry.shape != (4,) or not np.all(np.isfinite(geometry) & (geometry > 0)):
            raise ValueError(f"geometry must contain four positive inch values in order {FEATURES}")
        centers = self.weights[f"{family}/centers"]
        base = self.weights[f"{family}/base"]
        fz0 = float(self.weights[f"{family}/fz0"].item())
        if pooled:
            return base.copy(), fz0
        h = rbf_features(geometry, centers, self.kernel_scale)
        return base + h @ self.weights[f"{family}/head"], fz0

    def support_distance(self, family, geometry):
        """Distance to the closest measured configuration in kernel units."""
        centers = self.weights[f"{family}/centers"]
        return float(np.min(np.linalg.norm((centers - geometry) / self.kernel_scale, axis=1)))

    def predict(self, family, geometry, fz, *, slip_angle_deg=0.0,
                camber_deg=0.0, slip_ratio=0.0, pooled=False, lambda_mu=1.0):
        """Predict force in N for positive compressive load, degrees and slip ratio."""
        alpha = np.tan(np.deg2rad(slip_angle_deg))
        camber = np.sin(np.deg2rad(camber_deg))
        conditions = np.asarray(fz, dtype=float), alpha, camber, np.asarray(slip_ratio)
        params, fz0 = self.parameters(family, geometry, pooled=pooled)
        carrier = ()
        if family in CARRIER:
            pure_params, pure_fz0 = self.parameters(CARRIER[family], geometry, pooled=pooled)
            carrier = carrier_terms(family, pure_params, pure_fz0, conditions, lambda_mu)
        return force(family, params, fz0, conditions, carrier, lambda_mu)
