"""Data preparation for pressure validation on complete TTC sweeps."""
from dataclasses import replace
from functools import partial

import numpy as np

from r20_benchmark import BANDS_PSI, SPECS, load_record

FOLDS = 3


def with_scale(record):
    return replace(record, scale=float(np.percentile(np.abs(record.measured), 95)))


def tag(record):
    return record.sid.split("_", 1)[1]


def sweep_folds(record, bands):
    """Round-robin whole sweeps within each band, shuffled reproducibly."""
    rng = np.random.default_rng(729)
    indices = np.empty(record.measured.size, dtype=int)
    for band in BANDS_PSI:
        segments = rng.permutation(np.unique(record.segments[bands == band]))
        for i, segment in enumerate(segments):
            indices[record.segments == segment] = i % FOLDS
    return indices


def load_records(pool, data):
    return list(pool.map(partial(load_record, data_dir=data, require_pressure=True), SPECS))
