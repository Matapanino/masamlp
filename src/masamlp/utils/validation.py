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
    survival: bool = False, groups: Any = None, names: tuple[str, str] = ("X", "y"),
) -> None:
    """Warn if inputs of pandas were put in another order than the first of them that has an
    index. Call it on the original inputs, before conversion or splitting loses their labels."""
    parts = [(X, names[0])]
    if survival and isinstance(y, tuple) and len(y) in (2, 3):
        parts += zip(y, ("start", "time", "event")[-len(y):], strict=True)
    else:
        parts.append((y, names[1]))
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


def _answer_rows(y, classifier):
    if y.dtype.kind == "O":
        y = pd.factorize(y, sort=not classifier)[0]
    labels, counts = np.unique(y, return_counts=True)
    if not classifier:
        mode = counts.argmax()
        if counts[mode] * 20 < len(y):
            return None
        y = y != labels[mode]
        counts = np.array([counts[mode], len(y) - counts[mode]])
    eligible = (counts >= 10) & (counts <= len(y) - 10)
    if not classifier:
        eligible[1] = False
    if not eligible.any():
        return None
    # In class order each candidate is one interval. Two rows per interval
    # usually rule out a column before we read it whole.
    end = counts.cumsum()[eligible]
    start = end - counts[eligible]
    order = np.argsort(y, kind="stable")
    edges = np.r_[0, start, end, len(y)]
    sample = np.unique(np.r_[edges, edges - 1].clip(0, len(y) - 1))
    return order, start, end, sample, len(labels) == 2


def _answer(values, start, end, classifier, binary):
    codes = pd.factorize(values)[0] + 1  # all missing values share code zero
    counts = np.bincount(codes)
    blank_only = not classifier or (not binary and np.count_nonzero(counts) > 2)
    first = codes[start]
    possible = (first == codes[end - 1]) & (counts[first] == end - start)
    if blank_only:
        possible &= first == 0
    for i in np.flatnonzero(possible):
        if (codes[start[i]:end[i]] == first[i]).all():
            return start[i], start[i], ""
    # A value covering the outside must occur at one of the two ends.
    for j in (0, -1):
        if blank_only and codes[j] != 0:
            continue
        different = codes != codes[j]
        size = len(codes) - counts[codes[j]]
        left = different.argmax()
        i = np.searchsorted(start, left)
        if i < len(start) and start[i] == left and end[i] - left == size:
            if different[left:end[i]].all():
                return j, left, "not "
    return None


def _brief(value):
    text = repr(str(value)) if isinstance(value, str) else str(value)
    return text if len(text) <= 30 else text[:27] + "..."


def _event_value(x, event):
    codes = pd.factorize(x)[0]
    sides = (event, ~event)
    if codes[(~event).argmax()] == -1:
        sides = sides[::-1]  # name the blanks even when the other side is constant too
    for side in sides:
        i = side.argmax()
        if np.array_equal(codes == codes[i], side):
            value = "blank" if codes[i] == -1 else _brief(x.iloc[i])
            which = "with" if event[i] else "without"
            return f"is {value} in exactly the rows {which} an event"
    return None


def _follows(x, time, *, sample, ties=1):
    if x.dtype.kind in "Mm":
        v = ((x - x.min()) / pd.Timedelta(days=1)).to_numpy(float, na_value=np.nan)
    elif x.dtype.kind in "iuf":
        v = (
            x.to_numpy()  # older pandas cannot fill whole numbers with nan
            if isinstance(x.dtype, np.dtype)
            else x.to_numpy(float, na_value=np.nan)
        )
    elif x.dtype == object:
        present = x.notna().to_numpy()
        cells = x.to_numpy()[present]
        if not object_numbers(cells):
            return False
        v, time = cells.astype(float), time[present]
    else:
        return False
    keep = np.isfinite(v)
    v, t = v[keep], time[keep]
    if not sample and (len(v) < 30 or len(pd.unique(t)) < 10 or len(pd.unique(v)) < 10):
        return False
    ordered = v[np.lexsort((ties * v, t))]
    return (ordered[1:] >= ordered[:-1]).all()


def _not_ruled_out(head, event, time):
    """Without the columns of numbers that break both rules in a few rows, all at once: a table
    of genes has thousands."""
    if not isinstance(head, pd.DataFrame):
        head = pd.DataFrame(head)
    kinds = [isinstance(kind, np.dtype) and kind.kind in "iuf" for kind in head.dtypes]
    numbers = head if all(kinds) else head.loc[:, kinds]
    v = numbers.to_numpy(float)  # large whole numbers can only become equal
    out = np.ones(v.shape[1], dtype=bool)
    for side in (v[event], v[~event]):
        if len(side):
            out &= ((side != side[0]) & ~(np.isnan(side) & np.isnan(side[0]))).any(axis=0)
    order = np.argsort(time)
    v, later = v[order], np.diff(time[order]) > 0
    v[~np.isfinite(v)] = np.nan
    out &= ((v[1:] < v[:-1]) & later[:, None]).any(axis=0)
    left = np.ones(head.shape[1], dtype=bool)
    left[np.flatnonzero(kinds)[out]] = False
    return np.flatnonzero(left)


def _weighted_rows(X, y, weight):
    if weight is None:
        return X, y
    keep = np.asarray(weight, dtype=np.float32).reshape(-1) != 0
    if keep.all():
        return X, y
    if isinstance(X, list | tuple):
        X = [X[i] for i in np.flatnonzero(keep)]
    else:
        X = X.iloc[keep] if isinstance(X, pd.DataFrame) else X[keep]
    return X, y[keep]


def check_survival_answers(X: Any, y: np.ndarray, weight=None) -> None:
    """Check all causes together, before holding out rows."""
    if in_group() or len(y) < 20:
        return
    events, times = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            X, y = _weighted_rows(X, y, weight)
            if len(X) != len(y):
                return
            time, event = y[:, 0], y[:, 1] != 0
            sides = [np.flatnonzero(side) for side in (event, ~event)]
            check_event = min(map(len, sides)) >= 10
            check_time = len(y) >= 30 and y.shape[1] != 4
            if not (check_event or check_time):
                return
            # Both rules must still hold on any subset containing both sides, apart
            # from the minimum counts. Spread the sample over even a sorted table.
            rows = np.concatenate([
                s[np.linspace(0, len(s) - 1, min(200, len(s)), dtype=int)] for s in sides
            ])
            listed = isinstance(X, list | tuple)
            frame = isinstance(X, pd.DataFrame)
            width = len(X[0]) if listed else X.shape[1]
            left = range(width)
            if not listed:
                left = _not_ruled_out(X.iloc[rows] if frame else X[rows], event[rows], time[rows])
        except Exception:
            return

        def column(i, at):
            if listed:
                return pd.Series([row[i] for row in X] if at is None else [X[j][i] for j in at])
            if frame:
                return X.iloc[:, i] if at is None else X.iloc[at, i]
            return pd.Series(X[:, i] if at is None else X[at, i])

        for i in left:
            try:
                few = column(i, rows)
                name = repr(X.columns[[i]].tolist()[0]) if frame else f"X[:, {i}]"
                if check_event and _event_value(few, event[rows]):
                    if detail := _event_value(column(i, None), event):
                        events.append((name, detail))
                        continue
                # An all-blank sample of a list cannot tell us the column type.
                if not check_time:
                    continue
                if not (listed and few.isna().all()) and not _follows(few, time[rows], sample=True):
                    continue
                full = column(i, None)
                if _follows(full, time, sample=False):
                    # Known at the start of a stretch: also one value for each start.
                    if y.shape[1] == 3 and _follows(full, y[:, 2], sample=True, ties=-1):
                        continue
                    times.append((name, "never falls as the time in y grows"))
            except Exception:
                continue  # e.g. cells that cannot be hashed

    for hits, when in ((events, "after the event was known"), (times, "when watching ended")):
        if not hits:
            continue
        name, detail = hits[0]
        others = ", ".join(label for label, _ in hits[1:5])
        if len(hits) > 5:
            others += f" and {len(hits) - 5} more"
        also = f" Others of this kind: {others}." if others else ""
        warn(
            f"Possible answer in X: {name} {detail}.{also} "
            f"If it was filled in {when}, remove it before fitting. "
            "If it is known at prediction time, ignore this warning."
        )


def _numeric_head(table):
    # Keep the original precision, also for signed and unsigned integers side by side.
    if isinstance(table, pd.DataFrame):
        if table.dtypes.nunique() != 1:
            return None
        table = table.to_numpy()
    if isinstance(table, np.ndarray) and table.dtype.kind in "iuf":
        return table
    return None


def _target_candidates(head, y, classifier, width):
    v = _numeric_head(head)
    if v is not None:
        if classifier:
            return np.flatnonzero(((v == v[0]) == (y == y[0])[:, None]).all(axis=0))
        # _equal compares two float sizes in the smaller one.
        if v.dtype.kind == y.dtype.kind == "f":
            kind = min(v.dtype, y.dtype, key=lambda t: t.itemsize)
            v, y = v.astype(kind, copy=False), y.astype(kind, copy=False)
        if y.dtype.kind in "iuf":
            return np.flatnonzero((v == y[:, None]).all(axis=0))
    return range(width)


def _answer_candidates(small, width, classifier, binary, split):
    v = _numeric_head(small)
    if v is None:
        return range(width)
    blank = np.isnan(v)
    if not classifier:
        return np.flatnonzero(blank.any(axis=0))
    if binary:
        # Either side must have a value that occurs nowhere on the other.
        side = np.arange(len(v))[:, None] < split
        first = (v == v[0]) | (blank & blank[0])
        last = (v == v[-1]) | (blank & blank[-1])
        return np.flatnonzero((first == side).all(axis=0) | (last != side).all(axis=0))
    # In class order a two-valued flag can change at most twice.
    changes = ((v[1:] != v[:-1]) & ~(blank[1:] & blank[:-1])).sum(axis=0)
    return np.flatnonzero((changes > 0) & (blank.any(axis=0) | (changes <= 2)))


def check_target_column(X: Any, y: Any, weight=None, *, classifier: bool) -> None:
    """Check the original training rows, never just a fold or a refit's joined table."""
    if in_group():
        return
    listed = isinstance(X, list | tuple)

    def take(rows):
        if listed:
            return [X[row] for row in rows]
        return X.iloc[rows] if isinstance(X, pd.DataFrame) else X[rows]

    labels = None
    found = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # old NumPy, when text meets numbers
        try:
            # Before regression_target rounds Decimals or NumPy turns mixed labels into text.
            y = np.asarray(y, dtype=object if isinstance(y, list | tuple) else None)
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            X, y = _weighted_rows(X, y, weight)
            if y.ndim != 1 or len(y) < 20 or len(X) != len(y):
                return
            other = np.flatnonzero(y != y[0])
            if not len(other):
                return
            # A few rows of both sides of y rule out nearly every column, also in a table
            # that is sorted by y or has a target of many zeros.
            rows = np.unique(np.r_[:15, other[:15]])
            head = take(rows)
            width = len(head[0]) if listed else head.shape[1]
            candidates = range(width)
            if width > len(y):
                candidates = _target_candidates(head, y[rows], classifier, width)
        except Exception:
            return

        def column(table, i):
            if listed:
                return np.asarray([row[i] for row in table], dtype=object)
            return table.iloc[:, i].array if hasattr(table, "iloc") else table[:, i]

        for i in candidates if len(y) >= 30 else ():
            try:
                few = np.asarray(column(head, i))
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
                    same = np.flatnonzero(labels == 0)
                    if len(y) - np.bincount(labels).max() < 3:
                        return  # any sparse column can hit one or two rows
                col = np.asarray(column(X, i))
                # First-occurrence codes agree exactly for a bijection. With unique
                # labels any ID would qualify, so require literal equality then.
                if classifier and labels.max() + 1 < len(y):
                    # With many classes the head may contain just one row of class zero.
                    if col.dtype.kind in "iuf" and len(same) > 1 and col[0] != col[same[1]]:
                        continue
                    match = np.array_equal(pd.factorize(col)[0], labels)
                else:
                    match = _equal(col, y)
                if match:
                    found.append(i)
            except Exception:
                # Unhashable or incomparable cells must not prevent a fit.
                continue

        answers = []
        try:
            plan = _answer_rows(y, classifier)
            if plan is not None:
                order, start, end, sample, binary = plan
                small = take(order[sample])
                left, right = sample.searchsorted(start), sample.searchsorted(end)
                candidates = _answer_candidates(small, width, classifier, binary, right[0])
        except Exception:
            plan = None
        if plan is not None:
            skip = set(found)
            for i in candidates:
                if i in skip:
                    continue
                try:
                    if _answer(column(small, i), left, right, classifier, binary) is None:
                        continue
                    values = column(X, i)[order]
                    hit = _answer(values, start, end, classifier, binary)
                    if hit is None:
                        continue
                    if not answers:
                        j, k, side = hit
                        value = "blank" if pd.isna(values[j]) else _brief(values[j])
                        label = _brief(y[order[k]])
                        detail = f"is {value} in exactly the rows where y is {side}{label}"
                    answers.append(i)
                except Exception:
                    continue

    def name(i):
        try:
            return repr(X.columns[[i]].tolist()[0])
        except Exception:
            return f"X[:, {i}]"

    if found:
        names = [name(i) for i in found[:5]]
        more = f" and {len(found) - 5} more" if len(found) > 5 else ""
        what = "one to one with y" if classifier else "equal to y"
        warn(
            f"Possible target in X: {', '.join(names)}{more}, {what} in every row. "
            "Remove the target from X before fitting. If this is intentional and the value "
            "is available at prediction time, ignore this warning."
        )
    if answers:
        others = ", ".join(name(i) for i in answers[1:5])
        if len(answers) > 5:
            others += f" and {len(answers) - 5} more"
        also = f" Others of this kind: {others}." if others else ""
        warn(
            f"Possible answer in X: {name(answers[0])} {detail}.{also} "
            "If it was filled in after the answer was known, remove it before fitting. "
            "If it is known at prediction time, ignore this warning."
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


def _sizes(values: Any, weight: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    """The finite values without their signs, in order, and the share of the weight up to each.
    None if they count as less than 20 equal rows."""
    sizes = np.abs(np.asarray(values, dtype=np.float64))
    w = np.ones(len(sizes)) if weight is None else np.asarray(weight, dtype=np.float64)
    keep = np.isfinite(sizes) & (w > 0)
    sizes, w = sizes[keep], w[keep]
    if len(w) < 20:
        return None
    w = w / w.max()
    if w.sum() ** 2 < 19.99 * (w @ w):
        return None
    order = np.argsort(sizes)
    share = np.cumsum(w[order])
    return sizes[order], share / share[-1]


def _ends(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The visits around each event, or its time twice. Without an event, the last time twice,
    or nan if there was no visit."""
    if y.shape[1] < 4:
        return y[:, 0], y[:, 0]
    lower, upper = y[:, 2:].T
    lower = np.where((lower == 0) & np.isinf(upper), np.nan, lower)
    return lower, np.where(np.isfinite(upper), upper, lower)


def _far_apart(
    y: np.ndarray, valid: np.ndarray, weight: np.ndarray | None, scoring: np.ndarray | None
) -> tuple[float, float] | None:
    """The median size of both, if one table can hardly be on the scale of the other."""
    sides = _sizes(y, weight), _sizes(valid, scoring)
    if None in sides:
        return None
    at = np.concatenate([sizes for sizes, _ in sides])
    a, b = (np.r_[0, share][sizes.searchsorted(at, "right")] for sizes, share in sides)
    ours, other = (sizes[share.searchsorted(0.5)] for sizes, share in sides)
    far = np.abs(a - b).max() >= 0.8 - 1e-9 and max(ours, other) >= 3 * min(ours, other)
    return (ours, other) if far else None


def warn_target_scale(
    y: np.ndarray,
    valid: np.ndarray,
    weight: np.ndarray | None = None,
    scoring: np.ndarray | None = None,
    *,
    survival: bool = False,
) -> None:
    """Warn if the targets of the first ``eval_set`` can hardly be on the scale of training.

    Their sizes hardly overlap, with distribution functions that are at least 0.8 apart, which
    chance does not do with 20 rows, and the median size of one is at least 3 times the other.
    The second keeps later rows of a growing target, and years or prices that move little, silent.
    """
    if survival:
        if (y.shape[1] == 4) != (valid.shape[1] == 4):
            # True times must be far, on the same side, from both visits around an event.
            ends = zip(_ends(y), _ends(valid), strict=True)
            early, late = (_far_apart(a, b, weight, scoring) for a, b in ends)
            if None in (early, late) or (early[0] < early[1]) != (late[0] < late[1]):
                return
        # Of a row that no visit reached, nothing is known.
        y, valid = (np.where(np.isnan(_ends(t)[0]), np.nan, t[:, 0]) for t in (y, valid))
    if y.ndim == 1:
        y, valid = y[:, None], valid[:, None]
    sides = (_far_apart(y[:, i], valid[:, i], weight, scoring) for i in range(y.shape[1]))
    found = [(i, *typical) for i, typical in enumerate(sides) if typical]
    if not found:
        return
    i, ours, other = found[0]
    where = ""
    if y.shape[1] > 1:
        where = f" in column {i}" + (f" and {len(found) - 1} others" if len(found) > 1 else "")
    warn(
        f"The {'observed times' if survival else 'targets'} of the first eval_set{where} differ "
        f"greatly in size from those of training (typical absolute value {other:.3g}, in training "
        f"{ours:.3g}). Check that both have the same unit and the same transform, such as "
        "np.log1p. If the rows are from another time or group, the difference can be real"
    )
