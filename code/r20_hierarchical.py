"""Hierarchical R20 Pacejka inference. NumPy is the only runtime dependency."""
from collections.abc import Mapping

import numpy as np

import r20_geometry as rg

SWEEP_TERMS = {
    "lateral": ("B", "C", "D", "E", "Sh", "Sv"),
    "longitudinal": ("B", "C", "D", "E", "Sh", "Sv"),
    "gx": ("B", "C", "E", "Sh"),
    "gy": ("B", "C", "E", "Sh", "Sv"),
}
LOCAL_SCALE = {
    "lateral": [0.12, 0.08, 0.11, 0.22, 0.007, 0.08],
    "longitudinal": [0.12, 0.08, 0.10, 0.22, 0.007, 0.08],
    "gx": [0.20, 0.10, 0.26, 0.014],
    "gy": [0.20, 0.10, 0.26, 0.014, 0.09],
}


def sweep_terms(family, p, fz0, conditions, mu_y=None, xp=np, *, lambda_mu=1.0):
    """Decompose the deployed equations into the terms used in each sweep."""
    fz, alpha, camber, slip = conditions
    df = fz / fz0 - 1
    camber_sq = camber ** 2
    if family == "lateral":
        mu = (p[0] + p[1] * df) * lambda_mu / (1 + p[2] * camber_sq)
        stiffness = (p[4] * fz0
                     * xp.sin(p[7] * xp.arctan(fz / ((p[5] + p[8] * camber_sq) * fz0)))
                     / (1 + p[6] * camber_sq))
        sv_camber = fz * (p[20] + p[21] * df) * camber
        sh = p[11] + p[12] * df + (fz * (p[9] + p[10] * df) * camber - sv_camber) / (stiffness + 1e-8)
        e = (p[13] + p[14] * df) * (1 + p[17] * camber_sq - (p[15] + p[16] * camber) * xp.sign(alpha + sh))
        d = mu * fz
        return (stiffness / (d * p[3] + 1e-8), p[3], d, e, sh,
                (p[18] + p[19] * df) * fz + sv_camber), mu
    if family == "longitudinal":
        d = (p[0] + p[1] * df) * lambda_mu * fz
        stiffness = fz * (p[3] + p[4] * df) * xp.exp(p[5] * df)
        sh = p[6] + p[7] * df
        e = (p[8] + p[9] * df + p[10] * df ** 2) * (1 - p[11] * xp.sign(slip + sh))
        return (stiffness / (d * p[2]), p[2], d, e, sh, fz * (p[12] + p[13] * df)), None
    if family == "gx":
        b = (p[0] + p[2] * camber_sq) * xp.cos(xp.arctan(p[1] * slip))
        return (b, p[3], p[4] + p[5] * df, p[6]), None
    if family == "gy":
        b = (p[0] + p[3] * camber_sq) * xp.cos(xp.arctan(p[1] * (alpha - p[2])))
        dv = mu_y * fz * (p[9] + p[10] * df + p[11] * camber) * xp.cos(xp.arctan(p[12] * alpha))
        sv = dv * xp.sin(p[13] * xp.arctan(p[14] * slip))
        return (b, p[4], p[5] + p[6] * df, p[7] + p[8] * df, sv), None
    raise ValueError(f"unknown force family {family!r}")


def atan_shape(u, e, xp):
    return xp.arctan(u - e * (u - xp.arctan(u)))


def sweep_force(family, terms, conditions, pure=None, xp=np):
    _, alpha, _, slip = conditions
    if family not in rg.CARRIER:
        b, c, d, e, sh, sv = terms
        x = alpha if family == "lateral" else slip
        return d * xp.sin(c * atan_shape(b * (x + sh), e, xp)) + sv
    b, c, e, sh, *offset = terms
    x = alpha if family == "gx" else slip
    ratio = xp.cos(c * atan_shape(b * (x + sh), e, xp)) / xp.cos(c * atan_shape(b * sh, e, xp))
    gain = xp.clip(ratio, max=1.0) if xp is not np else np.minimum(ratio, 1.0)
    return pure * gain + (offset[0] if offset else 0.0)


def local_features(family, conditions, fz0, xp=np):
    fz, alpha, camber, _ = conditions
    load = xp.tanh((fz / fz0 - 1) / 0.65)
    inclination = xp.tanh(camber / 0.07)
    side = (xp.tanh(alpha / 0.13) if family in rg.CARRIER else inclination * 0)
    features = [load * 0 + 1, load, load ** 2, inclination, inclination ** 2,
                load * inclination]
    if family in rg.CARRIER:
        features.extend((side, side ** 2))
    return xp.stack(features, 0)


def adjust_terms(family, terms, local, conditions, xp=np):
    fz, _, _, slip = conditions
    if family not in rg.CARRIER:
        b, c, d, e, sh, sv = terms
        return (b * xp.exp(local[0]), c * xp.exp(local[1]), d * xp.exp(local[2]),
                e + local[3], sh + local[4], sv + fz * local[5])
    b, c, e, sh, *offset = terms
    result = (b * xp.exp(local[0]), c * xp.exp(local[1]), e + local[2], sh + local[3])
    if family == "gy":
        result += (offset[0] + fz * local[4] * xp.tanh(slip / 0.04),)
    return result


PRESSURE_NOMINAL_KPA = 82.7
PRESSURE_SCALE_KPA = 25.0


def pressure_coordinate(pressure_kpa, weight, xp=np):
    """Bound the pressure response and anchor it at nominal inflation."""
    return xp.tanh((pressure_kpa - PRESSURE_NOMINAL_KPA) * weight / PRESSURE_SCALE_KPA)


def pressure_parameters(params, slopes, geometry_slope, coordinate):
    """Apply linear and quadratic pressure terms to a Pacejka parameter vector."""
    shape = (-1,) + (1,) * coordinate.ndim
    return (params.reshape(shape) + (slopes[0] + geometry_slope).reshape(shape) * coordinate
            + slopes[1].reshape(shape) * coordinate ** 2)


def local_pressure_features(coordinate, load_feature, xp=np):
    return xp.stack((coordinate, coordinate ** 2, coordinate * load_feature), 0)


def validated_pressure(pressure_kpa):
    value = np.asarray(PRESSURE_NOMINAL_KPA if pressure_kpa is None else pressure_kpa, dtype=float)
    if np.any(~np.isfinite(value) | (value <= 0)):
        raise ValueError("pressure_kpa must be positive and finite")
    return value


ASPECT_SCALE = np.array([0.15])
TIRE_RIM_ASPECT_SCALE = np.array([0.15, 0.10])


def aspect_ratio(geometry):
    """Nominal sidewall height divided by section width for inch dimensions."""
    dimensions = np.asarray(geometry, dtype=float)
    diameter, width, rim = dimensions[..., 0], dimensions[..., 1], dimensions[..., 2]
    if np.any((diameter <= rim) | (width <= 0)):
        raise ValueError("aspect ratio requires positive width and a tire diameter larger than the rim")
    return ((diameter - rim) / (2 * width))[..., None]


def aspect_features(geometry, include_rim=False):
    """Return the tire ratio and, optionally, rim width divided by rim diameter."""
    tire = aspect_ratio(geometry)
    if not include_rim:
        return tire
    dimensions = np.asarray(geometry, dtype=float)
    rim = (dimensions[..., 3] / dimensions[..., 2])[..., None]
    return np.concatenate((tire, rim), axis=-1)


def geometry_head_features(geometry, centers, scale, weight):
    """Evaluate a Gaussian kernel with optional per-dimension distance weights."""
    delta = (geometry - centers) / scale
    return np.exp(-0.5 * (delta ** 2) @ weight)


class R20HierarchicalModel:
    """Evaluate the tire-level and sweep-level heads for a geometry specified in inches."""

    def __init__(self, path=None, *, pressure_aware=False):
        if pressure_aware:
            if path is not None:
                raise ValueError("choose a model path or pressure_aware=True")
            raise ValueError(
                "the retired pressure-conditioned checkpoint is available in Git at "
                "825580e:analysis/r20_pressure/pressure_compact.npz; pass its path explicitly"
            )
        elif path is None:
            from r20_runtime import load_weights

            path = load_weights("hierarchical")
        if isinstance(path, Mapping):
            self.weights = dict(path)
        else:
            with np.load(path, allow_pickle=False) as weights:
                self.weights = dict(weights)

    def _geometry_features(self, family, geometry):
        geometry = np.asarray(geometry, dtype=float)
        if geometry.shape != (4,) or np.any(~np.isfinite(geometry) | (geometry <= 0)):
            raise ValueError(f"expected four positive inch dimensions in order {rg.FEATURES}")
        centers = self.weights[f"{family}/centers"]
        scale = self.weights["kernel_scale_in"]
        weight = self.weights.get(f"{family}/kernel_weight")
        if "aspect_scale" in self.weights:
            scale = self.weights["aspect_scale"]
            geometry = aspect_features(geometry, include_rim=len(scale) == 2)
        if weight is None:
            h = rg.rbf_features(geometry, centers, scale)
        else:
            h = geometry_head_features(geometry, centers, scale, weight)
        aspect_weight = self.weights.get(f"{family}/aspect_weight")
        if aspect_weight is not None:
            aspect_weight = np.atleast_1d(aspect_weight)
            include_rim = len(aspect_weight) == 2
            scale = self.weights.get("aspect_weight_scale",
                                     TIRE_RIM_ASPECT_SCALE if include_rim else ASPECT_SCALE)
            h *= geometry_head_features(aspect_features(geometry, include_rim),
                                        aspect_features(centers, include_rim), scale, aspect_weight)
        return h

    def parameters(self, family, geometry, *, pressure_kpa=None):
        """Return P or R coefficients, with the coefficient axis first."""
        h = self._geometry_features(family, geometry)
        return self._tire_parameters(family, h, validated_pressure(pressure_kpa))

    def _tire_parameters(self, family, h, pressure_kpa):
        base = self.weights[f"{family}/base"]
        head = self.weights[f"{family}/head"]
        fz0 = float(self.weights[f"{family}/fz0"].item())
        params = base + h @ head
        slopes = self.weights.get(f"{family}/tire_pressure")
        if slopes is not None:
            coordinate = pressure_coordinate(pressure_kpa, self.weights[f"{family}/pressure_weight"])
            geometry_head = self.weights.get(f"{family}/geometry_pressure")
            geometry_slope = h @ geometry_head if geometry_head is not None else 0
            params = pressure_parameters(params, slopes, geometry_slope, coordinate)
        return params, fz0

    def _terms(self, family, geometry, conditions, tire_only, mu_y=None, pressure_kpa=None, *, lambda_mu=1.0):
        h = self._geometry_features(family, geometry)
        if pressure_kpa is None:
            pressure_kpa = np.asarray(PRESSURE_NOMINAL_KPA)
        params, fz0 = self._tire_parameters(family, h, pressure_kpa)
        terms, mu = sweep_terms(family, params, fz0, conditions, mu_y, lambda_mu=lambda_mu)
        if not tire_only:
            head = self.weights[f"{family}/local"]
            features = local_features(family, conditions, fz0).reshape(head.shape[1], -1)
            response = head @ features
            geometry_head = self.weights.get(f"{family}/local_geometry")
            if geometry_head is not None:
                response += np.tensordot(h, geometry_head, axes=1) @ features[:geometry_head.shape[-1]]
            pressure_head = self.weights.get(f"{family}/local_pressure")
            if pressure_head is not None:
                coordinate = pressure_coordinate(pressure_kpa, self.weights[f"{family}/pressure_weight"])
                coordinate = np.broadcast_to(coordinate, conditions[0].shape).reshape(-1)
                response += pressure_head @ local_pressure_features(coordinate, features[1])
            local = np.tanh(response).reshape((len(terms), *conditions[0].shape))
            scale = np.asarray(LOCAL_SCALE[family]).reshape((-1,) + (1,) * conditions[0].ndim)
            terms = adjust_terms(family, terms, local * scale, conditions)
        return terms, mu

    def _layers(self, family, geometry, conditions, tire_only, pressure_kpa=None, *, lambda_mu=1.0):
        pure = mu_y = None
        if family in rg.CARRIER:
            carrier_family = rg.CARRIER[family]
            carrier, mu_y = self._terms(carrier_family, geometry, conditions, tire_only,
                                         pressure_kpa=pressure_kpa, lambda_mu=lambda_mu)
            pure = sweep_force(carrier_family, carrier, conditions)
            if family == "gy":
                mu_y = carrier[2] / conditions[0]
        terms, _ = self._terms(family, geometry, conditions, tire_only, mu_y, pressure_kpa, lambda_mu=lambda_mu)
        return terms, pure

    @staticmethod
    def _inputs(fz, slip_angle_deg, camber_deg, slip_ratio, pressure_kpa, lambda_mu):
        *conditions, pressure, friction = np.broadcast_arrays(
            np.asarray(fz, dtype=float), np.tan(np.deg2rad(slip_angle_deg)),
            np.sin(np.deg2rad(camber_deg)), np.asarray(slip_ratio), validated_pressure(pressure_kpa),
            np.asarray(lambda_mu, dtype=float))
        return tuple(conditions), pressure, friction

    def coefficients(self, family, geometry, fz, *, slip_angle_deg=0.0, camber_deg=0.0,
                     slip_ratio=0.0, tire_only=False, pressure_kpa=None, lambda_mu=1.0):
        """Return named BCDE/BCES terms for the specified operating point."""
        conditions, pressure, friction = self._inputs(fz, slip_angle_deg, camber_deg, slip_ratio,
                                                     pressure_kpa, lambda_mu)
        terms, _ = self._layers(family, geometry, conditions, tire_only, pressure, lambda_mu=friction)
        return {name: np.broadcast_to(value, conditions[0].shape)
                for name, value in zip(SWEEP_TERMS[family], terms)}

    def predict(self, family, geometry, fz, *, slip_angle_deg=0.0, camber_deg=0.0,
                slip_ratio=0.0, tire_only=False, pressure_kpa=None, lambda_mu=1.0):
        """Predict force in N. Pressure is in kPa and defaults to 82.7."""
        conditions, pressure, friction = self._inputs(fz, slip_angle_deg, camber_deg, slip_ratio,
                                                     pressure_kpa, lambda_mu)
        terms, pure = self._layers(family, geometry, conditions, tire_only, pressure, lambda_mu=friction)
        return sweep_force(family, terms, conditions, pure)
