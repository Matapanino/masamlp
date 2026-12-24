"""Input validation helpers shared by the estimators."""

from __future__ import annotations

from typing import Any

import numpy as np


def as_list(value: Any) -> Any:
    """``value`` as JSON returns it: arrays and tuples as lists. A set becomes a list in
    one fixed order, so that it equals its saved copy."""
    if isinstance(value, set | frozenset):
        value = sorted(value, key=lambda item: (type(item).__name__, item))
    return np.asarray(value, dtype=object).tolist()


def as_sample_weight(weight: Any, n_rows: int) -> np.ndarray | None:
    """Validate per-row weights: 1-D, length ``n_rows``, finite, non-negative.

    Returns a float32 copy (the training dtype) or None for uniform weights. A copy,
    because retrieval models keep the weights, and the caller may reuse the array.
    """
    if weight is None:
        return None
    w = np.array(weight, dtype=np.float32).reshape(-1)
    if w.shape[0] != n_rows:
        raise ValueError(f"sample_weight has length {w.shape[0]}, expected {n_rows}")
    if not np.all(np.isfinite(w)):
        raise ValueError("sample_weight must be finite")
    if np.any(w < 0):
        raise ValueError("sample_weight must be non-negative")
    if not np.any(w > 0):
        raise ValueError("sample_weight must contain at least one positive weight")
    # A uniform vector carries no information. Route it through the exact
    # unweighted reduction so multiplying and dividing by the constant cannot
    # introduce floating-point drift in otherwise identical seeded fits.
    if np.all(w == w[0]):
        return None
    return w


def as_target(y: Any) -> np.ndarray:
    """Validate a target: numeric ndarray, 1-D or 2-D, no NaN."""
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim not in (1, 2):
        raise ValueError(f"y must be 1-D or 2-D, got shape {arr.shape}")
    if arr.dtype == object:
        # Class labels may legitimately be strings; numeric checks happen later.
        return arr
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("y contains NaN or infinite values")
    return arr


def check_consistent_length(n_rows: int, y: np.ndarray) -> None:
    if y.shape[0] != n_rows:
        raise ValueError(f"X has {n_rows} rows but y has {y.shape[0]}")
