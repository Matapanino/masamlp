"""Input validation helpers shared by the estimators."""

from __future__ import annotations

import warnings
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import issparse

from masamlp.utils.notices import in_group, warn


def _order_differs(left: pd.Index, right: pd.Index) -> str:
    """How two indexes of matched rows disagree: "all" if they hold the same labels in another
    order, "some" if that is true of at least a third of the rows, else "". """
    n = len(left)
    try:
        if n != len(right) or left.equals(right):
            return ""
        if not left.is_unique or not right.is_unique:
            return ""
        order = right.get_indexer(left)
        shared = order[order >= 0]
        # A target of the next row shifts the labels and keeps their order. Lookup can be
        # asymmetric, e.g. strings in a DatetimeIndex or points in intervals.
        if (np.diff(shared) > 0).all() or (left.get_indexer(right) >= 0).sum() != len(shared):
            return ""
        if len(shared) == n:
            return "all"
        # One part of a split table, beside values that were numbered anew
        anew = pd.RangeIndex(n)
        if 3 * len(shared) < n or left.equals(anew) or right.equals(anew):
            return ""
        return "some"
    except Exception:
        # Index labels can be unhashable or incomparable. This is only a hint.
        return ""


def check_index_order(
    X: Any, y: Any, sample_weight: Any = None, *, valid: int | None = None,
    survival: bool = False, groups: Any = None,
) -> None:
    """Warn if inputs of pandas were put in another order than the first of them that has an
    index. Call it on the original inputs, before conversion or splitting loses their labels."""
    parts = [(X, "X")]
    if survival and isinstance(y, tuple) and len(y) in (2, 3):
        parts += zip(y, ("start", "time", "event")[-len(y):], strict=True)
    else:
        parts.append((y, "y"))
    parts += [(sample_weight, "sample_weight"), (groups, "groups")]
    suffix = "" if valid is None else "_valid"
    prefix = "" if valid is None else f"eval_set[{valid}]: "
    parts = [(v.index, k + suffix) for v, k in parts if isinstance(v, pd.DataFrame | pd.Series)]
    for index, name in parts[1:]:
        first, x = parts[0]
        if not (rows := _order_differs(first, index)):
            continue
        if rows == "all":
            what = "the same index labels in another order"
            repair = f"use {name} = {name}.loc[{x}.index]"
        else:
            what = "many index labels in common, but in another order"
            repair = "put them in the same order before you split them"
        warn(
            f"{prefix}{x} and {name} have {what}. Rows are matched by position. If only one of "
            f"them was sorted or shuffled, {repair}. If {name} was made anew from rows in the "
            f"order of {x}, it is right, and {name} = {name}.set_axis({x}.index) ends this warning."
        )


def _equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two vectors agree, floats of two sizes in the smaller one."""
    if a.dtype != b.dtype:
        floats = a.dtype.kind == b.dtype.kind == "f"
        # As objects, because a common type would round integers above 2**53.
        kind = min(a.dtype, b.dtype, key=lambda t: t.itemsize) if floats else object
        a, b = a.astype(kind), b.astype(kind)
    return np.array_equal(a, b)


def check_target_column(X: Any, y: Any, *, classifier: bool) -> None:
    """Check the original training rows, never just a fold or a refit's joined table."""
    if in_group():
        return
    listed = isinstance(X, list | tuple)
    labels = None
    found = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # old NumPy, when text meets numbers
        try:
            # Before regression_target rounds Decimals or NumPy turns mixed labels into text.
            y = np.asarray(y, dtype=object if isinstance(y, list | tuple) else None)
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            if y.ndim != 1 or len(y) < 30 or len(X) != len(y):
                return
            other = np.flatnonzero(y != y[0])
            if not len(other):
                return
            # A few rows of both sides of y rule out nearly every column, also in a table
            # that is sorted by y or has a target of many zeros.
            rows = np.unique(np.r_[:15, other[:15]])
            if listed:
                head = [X[row] for row in rows]
            else:
                head = X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]
            width = len(head[0]) if listed else head.shape[1]
        except Exception:
            return

        def column(table, i):
            if listed:
                return np.asarray([row[i] for row in table], dtype=object)
            return np.asarray(table.iloc[:, i].array if hasattr(table, "iloc") else table[:, i])

        for i in range(width):
            try:
                few = column(head, i)
                # Another name for each class keeps the rows of the first class together.
                alike = (
                    np.array_equal(few == few[0], y[rows] == y[0])
                    if classifier
                    else _equal(few, y[rows])
                )
                if not alike:
                    continue
                if classifier and labels is None:
                    labels = pd.factorize(y)[0]
                    if len(y) - np.bincount(labels).max() < 3:
                        return  # any sparse column can hit one or two rows
                col = column(X, i)
                # First-occurrence codes agree exactly for a bijection. With unique
                # labels any ID would qualify, so require literal equality then.
                if classifier and labels.max() + 1 < len(y):
                    match = np.array_equal(pd.factorize(col)[0], labels)
                else:
                    match = _equal(col, y)
                if match:
                    found.append(i)
            except Exception:
                # Unhashable or incomparable cells must not prevent a fit.
                continue
    if found:
        names = [repr(X.columns[[i]].tolist()[0]) if hasattr(X, "columns") else f"X[:, {i}]"
                 for i in found[:5]]
        more = f" and {len(found) - 5} more" if len(found) > 5 else ""
        what = "one to one with y" if classifier else "equal to y"
        warn(
            f"Possible target in X: {', '.join(names)}{more}, {what} in every row. "
            "Remove the target from X before fitting. If this is intentional and the value "
            "is available at prediction time, ignore this warning."
        )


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
    w = _checked_weight(weight, n_rows, training=True)
    # A uniform vector carries no information. Route it through the exact
    # unweighted reduction so multiplying and dividing by the constant cannot
    # introduce floating-point drift in otherwise identical seeded fits.
    if np.all(w == w[0]):
        return None
    return w


def _checked_weight(weight: Any, n_rows: int, *, training: bool) -> np.ndarray:
    if np.ma.is_masked(weight):
        raise ValueError("sample_weight must be finite")
    w = np.array(weight, dtype=np.float32 if training else np.float64)
    if training:
        w = w.reshape(-1)  # keep accepting column vectors in training
    elif w.ndim != 1:
        raise ValueError("sample_weight must be 1-D")
    if w.shape[0] != n_rows:
        raise ValueError(f"sample_weight has length {w.shape[0]}, expected {n_rows}")
    if not np.all(np.isfinite(w)):
        raise ValueError("sample_weight must be finite")
    if np.any(w < 0):
        raise ValueError("sample_weight must be non-negative")
    if not np.any(w > 0):
        raise ValueError("sample_weight must contain at least one positive weight")
    return w


def row_weights(weight: Any, n_rows: int, name: str) -> np.ndarray:
    """Keep precision for metrics, and the relative scale of two tables for a refit."""
    try:
        return _checked_weight(weight, n_rows, training=False)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name}: {exc}") from exc


def eval_target(pair, y: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray | None]:
    if len(pair) == 2 or pair[2] is None:
        return y, None
    w = row_weights(pair[2], len(y), f"eval_set[{i}]")
    if np.all(w == w[0]):
        return y, None
    if np.any(w == 0):
        # Preserve row positions for retrieval, but never encode a placeholder label.
        y = y.copy()
        y[w == 0] = y[w.argmax()]
    return y, w


def check_pairs(eval_set: Any, *, survival: bool = False) -> None:
    """The ``eval_set=(X_valid, y_valid)`` of other libraries, which looks like two pairs."""
    if survival and any(isinstance(p, list | tuple) and len(p) == 3 for p in eval_set or []):
        raise ValueError("For survival, pass eval_set=[(X, y)] without validation weights")
    if not isinstance(eval_set, list | tuple) or len(eval_set) not in (2, 3):
        return
    X, y = eval_set[:2]
    if issparse(X) or getattr(X, "ndim", 0) == 2 or (
        isinstance(X, list) and len(X) > 3  # no (X, y), nor (X, y, weight)
    ) or (hasattr(y, "__iter__") and np.ndim(next(iter(y), ())) == 0):
        weights = ", w_valid" if len(eval_set) == 3 and not survival else ""
        raise ValueError(
            f"eval_set needs a list of pairs. Pass eval_set=[(X_valid, y_valid{weights})]"
        )


def count_rows(X: Any) -> int:
    check_rows(X)
    return len(X)


def check_rows(X: Any) -> None:
    if issparse(X):
        raise ValueError(
            "sparse input is not supported. Use OneHotEncoder(sparse_output=False) or "
            ".toarray() if the dense table fits in memory, or pass text columns without an encoder"
        )
    if not X if isinstance(X, list | tuple) else 0 in getattr(X, "shape", ())[:1]:
        raise ValueError("X has 0 rows, expected at least one row")


def as_table(X: Any, *, same_values: bool = True) -> Any:
    """A table of another library, such as polars, as a DataFrame. As an array it would lose
    the names, and columns in another order would be taken for the fitted ones."""
    if isinstance(X, pd.DataFrame):
        return X
    if not same_values:
        return X.to_pandas() if hasattr(X, "to_pandas") else X
    if isinstance(X, np.ma.MaskedArray):
        if not np.ma.is_masked(X):
            return X.data
        if X.dtype.kind in "mM":
            return X.filled(np.array("NaT", dtype=X.dtype))
        if X.dtype.kind != "f":
            X = X.astype(object)  # keep large integers and text intact
        return X.filled(np.nan)
    if not hasattr(X, "to_pandas"):
        if hasattr(X, "collect"):
            raise ValueError("X must be a 2-D table. Call X.collect() first")
        return X
    df = X.to_pandas()
    if isinstance(df, pd.DataFrame):
        for i, dtype in enumerate(df.dtypes):
            if dtype.kind == "O" and pd.api.types.infer_dtype(df.iloc[:, i]) == "date":
                try:
                    dates = pd.to_datetime(df.iloc[:, i])
                except pd.errors.OutOfBoundsDatetime:  # the year 9999 in pandas 1
                    continue
                df = df.copy(deep=False)
                df.isetitem(i, dates)
    return df


def object_numbers(cells: np.ndarray) -> bool:
    return all(
        isinstance(v, (int, float, np.integer, np.floating, Decimal))
        and not isinstance(v, (bool, np.timedelta64)) for v in cells.flat
    )


def check_mask(y: Any) -> None:
    if isinstance(y, np.ma.MaskedArray) and any(
        np.ma.is_masked(y[name]) for name in y.dtype.names or (...,)
    ):
        raise ValueError("y contains missing labels")


def check_missing_labels(arr: np.ndarray) -> None:
    if arr.dtype == object and pd.isna(arr).any():
        raise ValueError("y contains missing labels")
    if arr.dtype == object and pd.api.types.infer_dtype(arr.ravel()) in ("mixed", "mixed-integer"):
        if any(isinstance(v, str | bytes) for v in arr.flat) and any(
            isinstance(v, (int, float, np.number, Decimal)) for v in arr.flat
        ):
            raise ValueError("y mixes numbers and text. Use one type for all labels")


def as_target(y: Any) -> np.ndarray:
    """Validate a target: numeric ndarray, 1-D or 2-D, no NaN."""
    check_mask(y)
    arr = np.asarray(y)
    if arr.dtype.kind in "US" and isinstance(y, list | tuple):
        # NumPy has already turned nan into "nan" and numbers into strings.
        check_missing_labels(np.asarray(y, dtype=object))
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim not in (1, 2):
        raise ValueError(f"y must be 1-D or 2-D, got shape {arr.shape}")
    check_missing_labels(arr)
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise ValueError("y contains NaN or infinite values")
    return arr


def check_consistent_length(n_rows: int, y: np.ndarray) -> None:
    if y.shape[0] != n_rows:
        raise ValueError(f"X has {n_rows} rows but y has {y.shape[0]}")


def check_times(values: Any, what: str, since: str = "") -> None:
    # NumPy would count them in the unit of their type, which for pandas is mostly microseconds.
    kind = (given := np.asarray(values)).dtype.kind
    if kind in "mM" or kind == "O" and any(
        isinstance(v, date | timedelta | np.datetime64 | np.timedelta64 | pd.Period)
        for v in given.flat
    ):
        raise ValueError(
            f"{what} must be numbers, not dates or durations{since}, for example "
            "(end - begin) / pd.Timedelta(days=1)"
        )


def regression_target(values: Any) -> np.ndarray:
    y = as_target(values)
    check_times(y, "regression targets")
    if y.dtype == object:
        if not object_numbers(y):
            raise ValueError("regression targets must be numeric. Convert y with .astype(float)")
        y = y.astype(np.float64)
        if not np.isfinite(y).all():
            raise ValueError("y contains NaN or infinite values")
    return y


def warn_target_scale(
    y: np.ndarray,
    valid: np.ndarray,
    weight: np.ndarray | None = None,
    scoring: np.ndarray | None = None,
    *,
    survival: bool = False,
) -> None:
    """Warn if the targets of the first ``eval_set`` cannot be on the scale of training.

    The distribution functions of the two, or those of the distance from the median of
    training, are at least 0.8 apart. With 20 rows chance does not do that, whatever the
    distribution. A comparison of quantiles fails on many zeros beside a few large values.
    """
    if min(len(y), len(valid)) < 20:
        return
    if weight is not None:
        y = y[weight > 0]
    if scoring is not None:
        valid = valid[scoring > 0]
    if survival:
        y, valid = y[:, 0], valid[:, 0]
    if y.ndim == 1:
        y, valid = y[:, None], valid[:, None]

    def sorted_values(column):
        values = np.asarray(column, dtype=np.float64)
        return np.sort(values[np.isfinite(values)])

    def apart(a, b):
        at = np.concatenate([a, b])
        gap = a.searchsorted(at, "right") * len(b) - b.searchsorted(at, "right") * len(a)
        return 10 * int(np.abs(gap).max()) >= 8 * len(a) * len(b)

    for i in range(y.shape[1]):
        a, b = sorted_values(y[:, i]), sorted_values(valid[:, i])
        if min(len(a), len(b)) < 20:
            continue
        low, middle, high = np.percentile(a, [10, 50, 90])
        lo, mid, hi = np.percentile(b, [10, 50, 90])
        if apart(a, b):
            detail = f"median {mid:.3g} versus {middle:.3g} in training"
        elif apart(np.sort(np.abs(a - middle)), np.sort(np.abs(b - middle))):
            detail = (
                f"10th to 90th percentiles {lo:.3g} to {hi:.3g} versus "
                f"{low:.3g} to {high:.3g} in training"
            )
        else:
            continue
        name = "observed times" if survival else "targets"
        column = f" column {i}" if y.shape[1] > 1 else ""
        warn(
            f"The {name} in eval_set[0]{column} differ greatly from training ({detail}). "
            "Check that both use the same unit and the same transform",
            topic=f"target scale{column}",
        )
