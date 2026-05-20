from __future__ import annotations

from typing import List, Tuple

import numpy as np


def interpolate_nans(values: np.ndarray) -> np.ndarray:
    out = values.astype(float).copy()
    n = len(out)
    if n == 0:
        return out
    mask = ~np.isnan(out)
    if mask.sum() == 0:
        return out
    if mask.sum() == 1:
        out[np.isnan(out)] = out[mask][0]
        return out
    idx = np.arange(n)
    out[~mask] = np.interp(idx[~mask], idx[mask], out[mask])
    return out


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(values, kernel, mode="same")


def consecutive_true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    start = None
    for idx, flag in enumerate(mask):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            runs.append((start, idx - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs
