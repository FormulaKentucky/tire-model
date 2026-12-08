"""Named R20 force model weights used by tire_predict."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import r20_geometry as rg
import r20_hierarchical as rh
import tire_predict as tp


@dataclass(frozen=True)
class WeightSet:
    backend: str
    artifact: str
    use: str


# Paths identify the original fit. Inference reads the adjacent runtime bundle.
WEIGHT_SETS = {
    "nlls": WeightSet("measured", "analysis/force/baseline/nlls_controls.npz",
                      "Direct force-space calibration for a measured tire and family."),
    "hierarchical": WeightSet("hierarchical", "analysis/force/hierarchy/hierarchical_model.npz",
                              "Default geometry estimate for an unmeasured R20 setup. Huber cutoff 4.5%."),
    "pooled": WeightSet("pooled", "analysis/force/baseline/regularized_model.npz",
                        "Geometry-independent regularized NLLS control for an unseen setup."),
    "rbf": WeightSet("rbf", "analysis/force/baseline/regularized_model.npz",
                     "Regularized tire-level geometry model for comparison with the hierarchy."),
    "hierarchical_l2": WeightSet("hierarchical", "analysis/force/hierarchy/hier_l2.npz",
                                 "Squared-loss comparison, especially for combined longitudinal force."),
    "whole_size_candidate": WeightSet("hierarchical", "analysis/force/tuning/whole_size_candidate.npz",
                                      "Exploratory whole-size challenger. Huber cutoff 1.25%."),
    "rim_candidate": WeightSet("hierarchical", "analysis/force/tuning/rim_candidate.npz",
                                "Exploratory rim-width challenger for a known size. Huber cutoff 14%."),
}
PREFIXES = {"lateral": "lat_", "longitudinal": "long_", "gx": "GX_", "gy": "GY_"}
BUNDLE_PATH = Path(__file__).with_name("r20_force_weights.npz")


def catalog():
    """Return public model descriptions and the original fit locations."""
    return {name: {"use": entry.use, "artifact": entry.artifact}
            for name, entry in WEIGHT_SETS.items()}


@lru_cache(maxsize=1)
def read_bundle():
    with np.load(BUNDLE_PATH, allow_pickle=False) as archive:
        return dict(archive)


def load_weights(name):
    entry = WEIGHT_SETS[name]
    prefix = ("rbf" if entry.backend == "pooled" else name) + "/"
    return {key[len(prefix):]: array for key, array in read_bundle().items() if key.startswith(prefix)}


@lru_cache(maxsize=None)
def load_model(name):
    try:
        entry = WEIGHT_SETS[name]
    except KeyError:
        raise ValueError(f"unknown force model {name!r}. Choose from {', '.join(WEIGHT_SETS)}") from None
    weights = load_weights(name)
    if entry.backend == "hierarchical":
        return rh.R20HierarchicalModel(weights)
    if entry.backend in ("rbf", "pooled"):
        return rg.R20GeometryModel(weights)
    return weights

def target(tire, geometry, name):
    if tire is not None:
        if geometry is not None:
            raise ValueError("choose tire or geometry")
        tag = tp.TIRE_INDEX.get(tire, tire)
        if tag not in tp.TIRE_INDEX.values():
            raise KeyError(f"unknown R20 tire {tire!r}; supply geometry in inches for an unmeasured setup")
        return rg.geometry_for_tag(tag), tag
    if geometry is None:
        if name == "pooled":
            return load_model(name).weights["lateral/centers"].mean(axis=0), None
        raise ValueError("supply a measured tire or four geometry values in inches")
    dimensions = np.asarray(geometry, dtype=float)
    if (dimensions.shape != (4,) or not np.all(np.isfinite(dimensions) & (dimensions > 0))
            or dimensions[0] <= dimensions[2]):
        raise ValueError(f"expected a tire larger than its rim and four positive inch values in order {rg.FEATURES}")
    tag = next((sid for sid in tp.TIRE_INDEX.values()
                if np.array_equal(dimensions, rg.geometry_for_tag(sid))), None)
    return dimensions, tag


def coverage(tire, geometry):
    """Describe direct calibration and nearest measured geometry by force family."""
    dimensions, tag = target(tire, geometry, "hierarchical")
    measured = load_model("nlls")
    reference = load_model("rbf")
    result = {}
    for family in rg.FAMILIES:
        centers = reference.weights[f"{family}/centers"]
        distances = np.linalg.norm((centers - dimensions) / reference.kernel_scale, axis=1)
        i = int(distances.argmin())
        result[family] = {
            "measured": tag is not None and PREFIXES[family] + tag in measured,
            "nearest_geometry": tuple(map(float, centers[i])),
            "support_distance": float(distances[i]),
        }
    return result


def nlls_parameters(weights, family, tag):
    key = PREFIXES[family] + tag if tag is not None else None
    if key not in weights:
        raise KeyError(f"no direct NLLS {family} fit for {tag or 'this geometry'}; "
                       "choose model='hierarchical' for extrapolation")
    return tp._core(weights[key], family)


def parameters(tire, geometry, family, name):
    if family not in rg.FAMILIES:
        raise ValueError("named R20 models cover the four force families")
    model = load_model(name)
    dimensions, tag = target(tire, geometry, name)
    if name == "nlls":
        coeff, fz0 = nlls_parameters(model, family, tag)
    elif name in ("rbf", "pooled"):
        coeff, fz0 = model.parameters(family, dimensions, pooled=name == "pooled")
    else:
        coeff, fz0 = model.parameters(family, dimensions)
    if family not in rg.CARRIER:
        coeff = np.r_[coeff, dimensions[0], fz0]
    return dict(zip(tp.PARAM_NAMES[family], map(float, coeff)))


def evaluate(families, fz, angle, slip, camber, lambda_mu, *, tire, geometry, name):
    model = load_model(name)
    dimensions, tag = target(tire, geometry, name)
    if name != "nlls":
        options = {"pooled": name == "pooled"} if name in ("rbf", "pooled") else {}
        return tuple(model.predict(family, dimensions, fz, slip_angle_deg=angle, camber_deg=camber,
                                   slip_ratio=slip, lambda_mu=lambda_mu, **options)
                     for family in families)
    conditions = (np.asarray(fz, dtype=float), np.tan(np.deg2rad(angle)),
                  np.sin(np.deg2rad(camber)), np.asarray(slip, dtype=float))
    forces = []
    for family in families:
        coeff, fz0 = nlls_parameters(model, family, tag)
        carrier = ()
        if family in rg.CARRIER:
            pure, fz0 = nlls_parameters(model, rg.CARRIER[family], tag)
            carrier = rg.carrier_terms(family, pure, fz0, conditions, lambda_mu)
        forces.append(rg.force(family, coeff, fz0, conditions, carrier, lambda_mu))
    return tuple(forces)
