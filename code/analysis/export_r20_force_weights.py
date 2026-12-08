"""Package the selected R20 checkpoints for the main prediction API."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r20_runtime import BUNDLE_PATH, WEIGHT_SETS


def build():
    root = BUNDLE_PATH.parents[1]
    arrays = {}
    for name, spec in WEIGHT_SETS.items():
        if spec.backend == "pooled":
            continue  # The pooled coefficients are the base of the RBF checkpoint.
        with np.load(root / spec.artifact, allow_pickle=False) as source:
            for key in source:
                if "pressure" in key:
                    raise ValueError(f"unexpected pressure weights in {spec.artifact}")
                arrays[f"{name}/{key}"] = source[key]
    np.savez_compressed(BUNDLE_PATH, **arrays)


if __name__ == "__main__":
    build()
