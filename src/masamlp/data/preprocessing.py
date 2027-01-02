"""DataFrame/ndarray -> tensor-ready arrays, fitted on training data only.

The preprocessor owns everything the models need to consume raw tabular
input: numeric scaling, median imputation, and one of two categorical
encodings — index encoding for embeddings (index 0 reserved for
unknown/missing) or RealMLP-style one-hot (binary columns become a single
±1 feature; unknown/missing rows are all-zeros) appended to the numeric
block *before* scaling, exactly like the RealMLP-TD pipeline. With
``cat_missing="category"``, missing is the last category of a column that had
missing values in ``fit``, and only unknown stays 0.

Scalers: ``"quantile"`` (rank -> normal), ``"standard"``, ``"robust"``,
``"rssc"`` (RealMLP's robust-scale-smooth-clip: interquartile scaling with
min-max fallback followed by ``x / sqrt(1 + (x/3)^2)``), or ``"none"``.

State is plain JSON + arrays — no pickle — so saved models load with
``weights_only``-grade safety.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import suppress
from datetime import date
from decimal import Decimal, InvalidOperation
from itertools import chain
from typing import Any

import numpy as np
import pandas as pd
import torch

from masamlp.utils.notices import validating, warn
from masamlp.utils.validation import as_table, object_numbers

# 2024-01-31, 31.1.2024, 1/31/2024 or 1/31/24, with or without a time.
_YEAR, _MONTH, _DAY = r"[12]\d{3}", r"(?:0?[1-9]|1[0-2])", r"(?:0?[1-9]|[12]\d|3[01])"
_DATE = re.compile(
    rf"(?:{_YEAR}([-/.]){_MONTH}\1{_DAY}|{_DAY}([-/.]){_MONTH}\2{_YEAR}"
    rf"|{_MONTH}([-/.]){_DAY}\3{_YEAR}|(?:{_DAY}/{_MONTH}|{_MONTH}/{_DAY})/\d\d)(?:[ T].*)?"
)
_NUMBER = re.compile(
    r"[+-]?\s?[$€£¥]?\s?[+-]?"
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+,\d+|\d+(?:[.,]\d+)?|[.,]\d+)"
    r"\s?[%$€£¥]?"
)
_SCALERS = ("quantile", "midrank", "standard", "robust", "rssc", "none")
# "hybrid" (RealMLP-TD): one-hot for small-cardinality columns
# (<= onehot_max_categories), index encoding + embeddings for the rest.
_CAT_ENCODINGS = ("embedding", "onehot", "hybrid")
_ENOUGH_ROWS = 20  # with fewer, unknown categories only may be chance
_CAT_MISSING = ("unknown", "category")
#: Bound on common-scale values, in standard deviations.
_COMMON_LIMIT = 1e4
_ROWS_AT_ONCE = 100_000
_TENS = np.array([float(f"1e{p}") for p in range(40)])  # 10.0 ** p can be off by one rounding
# Categories are stored as the str() of their values, which JSON can hold. The same
# number has other strings in columns of other dtypes; _same_number lists them.
_MISSING = "__nan__"
_NUMBERS = (int, float, np.integer, np.floating)


def _cat_key(value: Any) -> str:
    # pd.isna covers None, float NaN, pd.NA, and pd.NaT (cell values are
    # scalars here); plain strings pass through.
    if value is None or (not isinstance(value, str | bytes) and pd.isna(value)):
        return _MISSING
    if isinstance(value, np.floating) and value.is_integer():
        return str(value.item())  # some versions of NumPy write float32(123456792) as 123456790.0
    return str(value)


def _same_number(value: Any, same_values: bool = False) -> Iterator[str]:
    """The keys of a number in columns of any dtype: ``1`` and ``1.0``. A nullable
    ``Float32`` writes 0.1 as "0.1", the other types as "0.10000000149011612"."""
    if not isinstance(value, _NUMBERS) or isinstance(value, bool):
        return
    if isinstance(value, np.generic):
        value = value.item()
    if value == 0:
        yield from ("0", "0.0", "-0.0")
        return
    whole = value % 1 == 0
    if not whole and same_values:
        yield str(float(value))
        with np.errstate(over="ignore", under="ignore"):
            narrow = [np.float32(value), np.float16(value)]
        for v in narrow:
            if v.item() == value:
                yield str(float(str(v)))
        for v in narrow:
            if float(str(v)) == value:
                yield str(v.item())
        return
    for kind in (int, float, np.float32) if whole else (float, np.float32):
        try:
            with np.errstate(over="ignore", under="ignore"):
                same = kind(value)
        except OverflowError:  # no int is infinite, no float holds 10**400
            continue
        if kind is np.float32 and not whole and len(str(value)) <= 12:  # before 0.24
            continue
        # As Python numbers: NumPy rounds a Python number to the type of what it is compared with.
        if (same.item() if isinstance(same, np.generic) else same) != value:
            continue
        # Models of 0.16 hold the text of NumPy for the values of a nullable Float32: by its version
        # "123456790.0" or "1.2345679e+08". Only the second cannot be another number of a float
        # column, which writes numbers from 1e16 on in this way.
        if not whole or kind in (int, float) or ("e" in str(same) and abs(value) < 1e16):
            yield str(same)


def _plain(value: Any) -> Any:
    """``Decimal("1.50")`` as the 1.5 of an array or of another library, if it is that number."""
    if not isinstance(value, Decimal) or value.is_nan() or value.adjusted() > 400:
        return value
    whole = value.is_finite() and value == value.to_integral_value()
    number = int(value) if whole else float(value)
    return number if Decimal(str(number)) == value else value


def _from_text(value: str) -> Decimal | str:
    """``"1.50"`` of a JSON or CSV file as the Decimal that `fit` had."""
    with suppress(InvalidOperation):
        if (number := Decimal(value)).is_finite():
            return number
    return value


def _find(mapping: dict[str, int], value: Any, default: int, same_values: bool = True) -> int:
    """The code of a value, which may have been fitted as another dtype."""
    key = _cat_key(value)
    if key in mapping or key == _MISSING:
        return mapping.get(key, default)
    others = _same_number(value, same_values)
    if isinstance(value, bool | np.bool_):  # NumPy makes numbers of them in a row with numbers
        others = _same_number(int(value))
    elif isinstance(value, _NUMBERS) and value in (0, 1):
        others = chain(others, [str(bool(value))])
    return next((mapping[key] for key in others if key in mapping), default)


# Object columns whose equal values always share one ``str()``. Anything else
# (``1``/``True``/``1.0`` in one column, ``Decimal("1.0")``/``Decimal("1.00")``)
# hashes equal but has separate keys.
_HASH_SAFE_OBJECTS = frozenset({"string", "integer", "boolean", "bytes", "date", "empty"})


def _hash_matches_key(col: pd.Series) -> bool:
    """True when equal cells are guaranteed to have equal ``_cat_key``s."""
    types = pd.api.types
    if isinstance(col.dtype, pd.CategoricalDtype):
        return True  # deduplicated by category code, never by value
    if types.is_object_dtype(col.dtype):
        return types.infer_dtype(col, skipna=True) in _HASH_SAFE_OBJECTS
    if types.is_float_dtype(col.dtype):
        # 0.0 == -0.0, but models from before 0.17 can hold both "0.0" and "-0.0".
        values = col.to_numpy(dtype=np.float64, na_value=np.nan)
        return not np.signbit(values[values == 0.0]).any()
    return True


def _factorize(col: pd.Series) -> tuple[np.ndarray, list[Any]]:
    """``(codes, values)``: ``values[codes[i]]`` has the type and key of cell ``i``, and
    code -1 is missing. What follows then runs once per value: once per cell, it
    dominated preprocessing on wide categorical tables."""
    if _hash_matches_key(col):
        codes, uniques = pd.factorize(col)
        # Through a Series, so that values are boxed as in the column.
        return codes, list(pd.Series(uniques))
    cells = list(col)
    kinds = list(zip(map(type, cells), map(_cat_key, cells), strict=True))
    values = {kind: v for kind, v in zip(kinds, cells, strict=True) if kind[1] != _MISSING}
    index = {kind: k for k, kind in enumerate(values)}
    return np.array([index.get(k, -1) for k in kinds], dtype=np.int64), list(values.values())


def _category_precision(dtype: Any) -> np.dtype | None:
    if isinstance(dtype, pd.CategoricalDtype):
        dtype = dtype.categories.dtype
    return _precision(dtype)


def _short_keys(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    # Keep integral identifiers exact: 123456792 can print as 123456790 in float32.
    fractions = values != np.rint(values)
    values[fractions] = _shortest(values[fractions], dtype)
    return values


def _category_column(col: pd.Series) -> pd.Series:
    """Use the short spelling of narrow fractions, without converting Decimal ids."""
    dtype = _category_precision(col.dtype)
    if dtype is None:
        return col
    values = col.to_numpy(dtype=float, na_value=np.nan, copy=True)
    return pd.Series(_short_keys(values, dtype), index=col.index, name=col.name)


def _fit_categories(col: pd.Series) -> tuple[list[str], bool]:
    """The sorted keys of a column's categories, and whether cells are missing."""
    codes, values = _factorize(col)
    if (dtype := _category_precision(col.dtype)) is not None:
        values = _short_keys(np.asarray(values, dtype=float), dtype).tolist()
    values = list(map(_plain, values))
    keys = {_cat_key(v) for v in values} - {_MISSING}
    if not _hash_matches_key(col):  # 1 and 1.0 in one column are one category
        keys = {
            next((k for k in _same_number(v) if k in keys), _cat_key(v))
            if isinstance(v, _NUMBERS) and v % 1 == 0 else _cat_key(v) for v in values
        }
    return sorted(keys), bool((codes < 0).any())


def _lookup_codes(
    col: pd.Series, mapping: dict[str, int], default: int, *, same_values: bool = True,
    decimal: bool = False,
) -> np.ndarray:
    """The code in ``mapping`` of every cell; ``default`` if it has none."""
    codes, values = _factorize(col)
    if same_values:
        if (dtype := _category_precision(col.dtype)) is not None:
            short = _short_keys(np.asarray(values, dtype=float), dtype).tolist()
            values = [s if str(s) in mapping else v for s, v in zip(short, values, strict=True)]
        if decimal:
            values = [
                _from_text(v) if isinstance(v, str) and v not in mapping else v for v in values
            ]
        values = [v if str(v) in mapping else _plain(v) for v in values]
    # The extra last slot is what code -1 (missing) indexes.
    table = [_find(mapping, value, default, same_values) for value in [*values, None]]
    return np.array(table, dtype=np.int64)[codes]


def _as_float(block: pd.DataFrame) -> np.ndarray:
    try:
        return block.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
    except (TypeError, ValueError):
        for i, name in enumerate(block.columns):
            for value in block.iloc[:, i].dropna():
                try:
                    float(value)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"column {str(name)!r} is one of numbers, and it holds {value!r}"
                    ) from None
        raise


def _precision(dtype: Any) -> np.dtype | None:
    """``float32`` or ``float16``, in whatever form, else None."""
    if isinstance(dtype, pd.SparseDtype):
        dtype = dtype.subtype
    dtype = getattr(dtype, "numpy_dtype", dtype)
    return dtype if dtype.kind == "f" and dtype.itemsize < 8 else None


def _shortest(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """The shortest decimal that rounds to the cell of this type, such as 0.1 for the
    ``float32`` 0.10000000149. ``values`` is one float64 column, and is overwritten."""
    half = dtype.itemsize == 2
    size = np.abs(values)
    # Powers of two have asymmetric rounding intervals. Subnormals may need
    # fewer digits, and above 10**22 the scale itself would be rounded.
    present = size > 0
    special = (size < (2**-14 if half else 1e-14)) | (size >= 1e28)
    special |= (np.frexp(size)[0] == 0.5) & ((size < 1) | (size >= 2**np.finfo(dtype).nmant))
    rows = np.flatnonzero(present & ~special)
    special &= present
    if special.any():
        unique, inverse = np.unique(values[special], return_inverse=True)
        values[special] = unique.astype(dtype).astype(str).astype(float)[inverse]
    v = values[rows]
    exponent = np.floor(np.log10(abs(v)))
    with np.errstate(over="ignore", under="ignore"):
        for digits in (range(2, 5) if half else range(5, 9)):
            p = digits - exponent
            scale = _TENS[np.abs(p).astype(int)]
            c = np.rint(v * scale) / scale
            large = p < 0
            if large.any():
                c[large] = np.rint(v[large] / scale[large]) * scale[large]
            values[rows] = c
            more = c.astype(dtype) != v
            if not more.any():
                break
            rows, v, exponent = rows[more], v[more], exponent[more]
    return values


def _nearest(sorted_values: list[Any] | np.ndarray, values: np.ndarray) -> np.ndarray:
    """Index of the closest entry of ``sorted_values``."""
    grid = np.asarray(sorted_values)
    right = np.clip(np.searchsorted(grid, values), 0, len(grid) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(values - grid[left]) <= np.abs(grid[right] - values), left, right)


def _spellings(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The range around each of these sorted numbers that is the same number but for the rounding
    of ``float32``: 0.1 is also 0.10000000149011612, which ``df.to_numpy()`` can make of it, and
    the reverse. It ends halfway to the next number. Whole numbers, which can be ids or times,
    those that are the same in both types and those that ``float32`` cannot tell apart have none."""
    with np.errstate(over="ignore", under="ignore"):
        narrow = x.astype(np.float32)
        single = narrow.astype(float)
        fraction = np.isfinite(single) & (single != np.rint(single))
        alike = single[1:] == single[:-1]
        fraction &= ~(np.r_[False, alike] | np.r_[alike, False])
        half_step = np.zeros(len(x))
        half_step[fraction] = np.spacing(np.abs(narrow[fraction])) / 2
    single[~fraction] = x[~fraction]
    short = x.copy()
    short[fraction] = _shortest(single[fraction], np.dtype(np.float32))
    low, high = np.minimum(np.minimum(x, single), short), np.maximum(np.maximum(x, single), short)
    rounded = (single == x) & (short != x)  # every double near it can be the one of the table
    low[rounded], high[rounded] = (x - half_step)[rounded], (x + half_step)[rounded]
    middle = x[:-1] / 2 + x[1:] / 2
    before = np.nextafter(middle, -np.inf)
    return np.maximum(low, np.r_[-np.inf, middle]), np.minimum(high, np.r_[before, np.inf])


def _flat_steps(knots: np.ndarray, ranks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points of ``np.interp`` for these ranks, with one rank for all spellings of a knot. The
    ranks jump at a number of many rows, and as normal scores they are steep at both ends."""
    x, rows = np.unique(knots, return_counts=True)
    start = np.flatnonzero(np.r_[True, np.diff(x) > 1e-12 * np.abs(x[1:])])
    if len(start) < len(x):  # interpolation writes some numbers twice: 0.7 and 0.7000000000000001
        def likely(k):  # to be the number itself
            return np.float32(x[k]) == x[k], rows[k], -len(str(x[k]))

        # In days with fractions of a second all neighbours are alike, but not the two ends.
        last = np.r_[start[1:], len(x)] - 1
        one = (start < last) & (x[last] - x[start] <= 1e-12 * np.abs(x[start]))
        x = x[[k for a, b, same in zip(start, last, one, strict=True)
               for k in ([max(range(a, b + 1), key=likely)] if same else range(a, b + 1))]]
    low, high = _spellings(x)
    flat = low < high
    if not flat.any():
        return knots, ranks
    low, high, rank = low[flat], high[flat], np.interp(x[flat], knots, ranks)
    # Beside each range the line goes on as it was.
    beside = np.concatenate([np.nextafter(low, -np.inf), np.nextafter(high, np.inf)])
    x = np.concatenate([knots, beside])
    y = np.concatenate([ranks, np.interp(beside, knots, ranks)])
    at = np.searchsorted(low, x, side="right") - 1
    apart = (at < 0) | (x > high[at])
    x, y = np.concatenate([x[apart], low, high]), np.concatenate([y[apart], rank, rank])
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def _typed(col: pd.Series) -> pd.Series:
    """A numeric field may arrive as a category of dates or a row of Python objects."""
    if isinstance(col.dtype, pd.CategoricalDtype):
        dtype = col.cat.categories.dtype
        if dtype.kind in "mMf":
            return col.astype(dtype)
    if col.dtype == object:
        col = col.where(col.notna(), None)
        inferred = col.infer_objects()
        if inferred.dtype.kind in "mM":
            return inferred
    return col


def _numeric_column(col: pd.Series) -> np.ndarray:
    col = _typed(col)
    if col.dtype.kind in "mM":
        return _seconds(col)
    values = _as_float(col.to_frame())[:, 0]
    dtype = _precision(col.dtype)
    return values if dtype is None else _short_keys(values, dtype)


def _seconds(col: pd.Series, *, exact: bool = True) -> np.ndarray:
    """Dates as seconds since 1970 in UTC, durations as seconds; NaT is NaN."""
    # Microseconds hold every year that pandas can.
    unit = f"{col.dtype.kind}8[us]"
    # Arrow turns missing dates and durations into NaT. Pandas can pass pd.NA
    # to NumPy instead, or round a duration through a Python timedelta.
    if isinstance(col.dtype, pd.ArrowDtype) and (exact or col.dtype.kind == "M"):
        ticks = col.array.__arrow_array__().to_numpy()
    elif exact and col.dtype == np.dtype("timedelta64[ns]"):
        ticks = col.to_numpy()
    else:
        ticks = col.to_numpy(dtype=unit)
    micros = ticks.astype(unit, copy=False)
    seconds = np.where(np.isnat(micros), np.nan, micros.astype(np.int64) / 1e6)
    if exact and ticks.dtype == np.dtype("timedelta64[ns]"):
        ns = ticks.view(np.int64)
        # Whole microseconds must round as before, even beyond 2**53 ns.
        finer = (ns % 1000 != 0) & ~np.isnat(ticks)
        seconds[finer] = ns[finer] / 1e9
    return seconds


def _normal_ppf(u: np.ndarray) -> np.ndarray:
    # Inverse normal CDF via torch.erfinv — torch is a hard dependency, scipy
    # is not.
    t = torch.from_numpy(2.0 * u - 1.0)
    return (math.sqrt(2.0) * torch.erfinv(t)).numpy()


def _column_quantiles(x: np.ndarray, m: int) -> np.ndarray:
    """``np.quantile(x, np.linspace(0, 1, m), axis=0)`` with one sort per column, in place.

    NumPy selects the ``m`` positions one by one, which is slow for columns with
    many equal values: 0.5 s for 150 one-hot columns of 3000 rows.
    """
    x.sort(axis=0)
    position = np.linspace(0.0, 1.0, m) * (len(x) - 1)
    below = np.floor(position).astype(np.int64)
    low, high = x[below], x[np.minimum(below + 1, len(x) - 1)]
    share = (position - below)[:, None]
    # The same two formulas as NumPy, for identical rounding.
    return np.where(share < 0.5, low + (high - low) * share, high - (high - low) * (1 - share))


def _quartiles(x: np.ndarray) -> np.ndarray:
    """Median, lower and upper quartile of every column, with a copy of one at a time."""
    out = np.empty((3, x.shape[1]))
    for j in range(x.shape[1]):
        out[0, j] = np.median(x[:, j])
        out[1:, j] = np.quantile(x[:, j], (0.25, 0.75))
    return out


def _spread(x: np.ndarray, q25: np.ndarray, q75: np.ndarray) -> np.ndarray:
    """The interquartile range of each column, or half its whole range where that is zero."""
    return np.where(q75 == q25, 0.5 * (x.max(axis=0) - x.min(axis=0)), q75 - q25)


def as_matrix(X: Any) -> np.ndarray:
    """``X`` as an array in which the numbers of mixed rows are still numbers."""
    if isinstance(X, list | tuple):
        dtypes = {getattr(row, "dtype", None) for row in X}
        if None in dtypes or len(dtypes) > 1:  # not rows that are arrays of one type
            # Else NumPy makes text of the numbers and numbers of the booleans.
            return np.asarray(X, dtype=object)
        X = [np.asarray(row) for row in X]  # NumPy 1 does not look into a list of tensors
    arr = np.asarray(X)
    if arr.dtype.kind in "US" and not isinstance(X, np.ndarray):
        arr = np.asarray(X, dtype=object)
    return arr


def check_one_column(names: list[str], name: str) -> None:
    if (n := names.count(name)) > 1:
        raise ValueError(f"{name!r} is the name of {n} columns; rename them to choose one")


def _holds_dates(col: pd.Series) -> bool:
    """Whether the first cells are dates as text, or as Python or pandas objects."""
    cells = col.head(20)
    return len(cells) > 0 and all(
        isinstance(cell, date | pd.Period)
        or (isinstance(cell, str) and _DATE.fullmatch(cell) is not None) for cell in cells
    )


def _number_as_text(cells: pd.Series, n_rows: int) -> str | None:
    """An example with punctuation, if the cells look like numbers, but for a few marks such
    as "?" of those that are missing. Digits alone are often codes."""
    if len(cells) < _ENOUGH_ROWS:
        return None
    sample = cells
    if len(cells) > 1000:
        sample = cells.iloc[np.linspace(0, len(cells) - 1, 1000, dtype=int)]
    text = [v for v in sample if isinstance(v, str)]
    numbers = [v for v in text if _NUMBER.fullmatch(v.strip())]
    others = {v for v in text if not _NUMBER.fullmatch(v.strip())}
    if len(text) < _ENOUGH_ROWS or len(numbers) < (0.5 if len(others) <= 3 else 0.95) * len(text):
        return None
    marked = [v for v in numbers if v.strip().strip("+-0123456789")]
    sure = [v for v in marked if re.search("[$€£¥%,]", v)]  # 3.10 can be a version
    different = cells.nunique()
    if len(sure) >= 3 and different >= min(0.1 * n_rows, 100):
        return sure[0]
    if len(marked) >= 0.1 * len(numbers) and different >= 0.1 * n_rows:
        return marked[0]
    return None


def check_cat_min_count(value: int | None) -> None:
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1
    ):
        raise ValueError("cat_min_count must be a positive integer or None")


class TabularPreprocessor:
    """Fit on train data; transform any split to ``(x_num, x_cat)`` arrays."""

    # Pickles from before 0.16 lack these attributes: their column order is
    # unchecked, and they have no missing indicators or common scale.
    fitted_dataframe_ = False
    numeric_missing = "impute"
    cat_missing = "unknown"
    cat_min_count = None
    rare_keys_: dict[int, list[str]] = {}
    unseen_rare_: list[int] = []  # the columns whose merged level takes values not seen in fit
    # Before 0.17, dates were categories, or numbers in the unit of their dtype.
    times_in_seconds_ = False
    # Before 0.21, large integers next to a missing cell and durations were rounded.
    exact_values_ = False
    # Before 0.24, the two preprocessors read single precision differently.
    same_values_ = False
    dates_: list[int] = []
    decimal_categories_: list[int] = []
    held_: dict[int, str] = {}
    # Before 0.25, a column of numbers that arrives blank was not noticed.
    blank_share_: dict[int, float] = {}
    ranges_: dict[int, tuple[float, float, int, str]] = {}
    steps_: list[list[tuple[np.ndarray, np.ndarray]]] = []
    # And the scaler "quantile" ranked one-hot columns too: an unknown category (0) was next to one
    # of two known ones.
    onehot_ranked_ = True
    missing_pos_: list[int] = []
    common_idx_: list[int] = []

    def __init__(
        self,
        numeric_scaler: str = "quantile",
        categorical_features: str | list[int] | list[str] | list[bool] | None = "auto",
        max_quantiles: int = 1000,
        cat_encoding: str = "embedding",
        onehot_max_categories: int = 9,
        numeric_missing: str = "impute",
        common_scale_cols: list[str] | None = None,
        cat_missing: str = "unknown",
        cat_min_count: int | None = None,
    ) -> None:
        if numeric_missing not in ("impute", "indicator"):
            raise ValueError(
                f"numeric_missing must be 'impute' or 'indicator', got {numeric_missing!r}"
            )
        if numeric_scaler not in _SCALERS:
            raise ValueError(f"numeric_scaler must be one of {_SCALERS}")
        if cat_encoding not in _CAT_ENCODINGS:
            raise ValueError(f"cat_encoding must be one of {_CAT_ENCODINGS}")
        if cat_missing not in _CAT_MISSING:
            raise ValueError(f"cat_missing must be one of {_CAT_MISSING}, got {cat_missing!r}")
        check_cat_min_count(cat_min_count)
        self.numeric_scaler = numeric_scaler
        self.categorical_features = categorical_features
        self.max_quantiles = max_quantiles
        self.cat_encoding = cat_encoding
        self.onehot_max_categories = onehot_max_categories
        self.numeric_missing = numeric_missing
        # These columns estimate the same quantity: one center and scale for
        # all of them keeps their differences meaningful.
        self.common_scale_cols = common_scale_cols
        self.cat_missing = cat_missing
        self.cat_min_count = None if cat_min_count is None else int(cat_min_count)

    def __getstate__(self) -> dict[str, Any]:
        return {**vars(self), "steps_": []}  # larger than all the rest, and `transform` makes them

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, X: Any) -> TabularPreprocessor:
        self.onehot_ranked_ = False
        df = self._fit_frame(X)
        if isinstance(self.categorical_features, str):
            # The dates that "auto" finds go last: options hold positions of the others.
            kinds = [dtype.kind for dtype in df.dtypes]
            self.numeric_idx_.sort(key=lambda i: kinds[i] in "mM")

        self.categories_: list[list[str]] = []
        self.rare_keys_, self.unseen_rare_ = {}, []
        for pos, i in enumerate(self.categorical_idx_):
            col = df.iloc[:, i]
            keys, missing = _fit_categories(col)
            if self.cat_min_count is not None and len(keys) > self.onehot_max_categories:
                mapping = {key: k + 1 for k, key in enumerate(keys)}
                codes = _lookup_codes(col, mapping, default=0)
                counts = np.bincount(codes, minlength=len(keys) + 1)[1:]
                rare = counts < self.cat_min_count
                if rare.any():
                    self.rare_keys_[pos] = [key for k, key in enumerate(keys) if rare[k]]
                    if counts[rare].sum() >= self.cat_min_count:  # else a few rows would decide
                        self.unseen_rare_.append(pos)
                    if rare.all():
                        warn(
                            f"every value of column {str(df.columns[i])!r} has fewer rows of `fit` "
                            f"than cat_min_count={self.cat_min_count}, so they all are one level "
                            "and the model cannot tell them apart",
                            topic=f"one level in {str(df.columns[i])!r}",
                        )
                    keys = [key for k, key in enumerate(keys) if not rare[k]]
                    keys.append(self.rare_keys_[pos][0])  # represents the merged level
            if missing and self.cat_missing == "category":
                keys.append(_MISSING)  # last, so that the other codes stay the same
            self.categories_.append(keys)
        self._resolve_cat_split()
        num = self._matrix(df)
        self.missing_pos_ = []
        if self.numeric_missing == "indicator" and self.numeric_idx_:
            raw = num[:, : len(self.numeric_idx_)]
            self.missing_pos_ = np.flatnonzero(~np.isfinite(raw).all(axis=0)).tolist()

        self.medians_ = np.zeros(num.shape[1], dtype=np.float64)
        self.blank_share_ = {}
        for j in range(num.shape[1]):
            col = num[:, j]
            finite = col[np.isfinite(col)]
            self.medians_[j] = np.median(finite) if finite.size else 0.0
            if finite.size and j < len(self.numeric_idx_):
                self._record_range(df, self.numeric_idx_[j], finite)
        num = self._impute(num)
        self.common_idx_ = [
            j for j, i in enumerate(self.numeric_idx_)
            if self.feature_names_in_[i] in (self.common_scale_cols or ())
        ]
        if self.common_idx_:
            block = num[:, self.common_idx_]
            self.common_center_ = float(block.mean())
            varies = block.max() > block.min()  # the std of tiny values can still be 0
            self.common_scale_ = (float(block.std()) or 1.0) if varies else 1.0

        if self.numeric_scaler in ("quantile", "midrank"):
            m = int(min(self.max_quantiles, max(num.shape[0], 2)))
            self.quantiles_ = _column_quantiles(num, m).T
            self._set_steps()
            self.constant_ = (
                self.quantiles_[:, 0] == self.quantiles_[:, -1]
                if num.shape[1]
                else np.zeros(0, dtype=bool)
            )
        elif self.numeric_scaler == "standard":
            self.center_ = num.mean(axis=0)
            # A constant column's std can be a rounding error instead of zero.
            varies = num.max(axis=0) > num.min(axis=0)
            std = num.std(axis=0)
            self.scale_ = np.where(varies & (std > 0), std, np.inf)  # a constant one stays 0
        elif self.numeric_scaler == "robust":
            self.center_, q25, q75 = _quartiles(num)
            scale = _spread(num, q25, q75)
            self.scale_ = np.where(scale > 0, scale, np.inf)
        elif self.numeric_scaler == "rssc":
            # RealMLP: factor 0 for train-constant features (stay constant later).
            self.center_, q25, q75 = _quartiles(num)
            quant_diff = _spread(num, q25, q75)
            factors = 1.0 / (quant_diff + 1e-30)
            factors[quant_diff == 0.0] = 0.0
            self.factors_ = factors
        return self

    # ------------------------------------------------------------------ #
    # Transform
    # ------------------------------------------------------------------ #
    def transform(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        df = self._transform_frame(X)
        n_num, n_cat = self.transform_width()
        x_num = np.empty((len(df), n_num), dtype=np.float32)
        x_cat = np.empty((len(df), n_cat), dtype=np.int64)
        counts = self._range_counts(len(df))
        # Some rows at a time: a step needs several float64 copies of what it works on.
        for start in range(0, len(df), _ROWS_AT_ONCE):
            rows = slice(start, start + _ROWS_AT_ONCE)
            x_num[rows], x_cat[rows] = self._transform(df.iloc[rows], counts, len(df))
        self._warn_range(counts, len(df))
        return x_num, x_cat

    def _set_steps(self) -> None:
        """What `_transform` interpolates for every column of numbers."""
        ranks = np.linspace(0.0, 1.0, self.quantiles_.shape[1] if len(self.quantiles_) else 0)
        self.steps_ = []
        for j, q in enumerate(self.quantiles_):
            sides = [q, -q[::-1]] if self.numeric_scaler == "midrank" else [q]
            exact = not self.same_values_ or j >= len(self.numeric_idx_) or j in self.common_idx_
            self.steps_.append([(x, ranks) if exact else _flat_steps(x, ranks) for x in sides])

    def _transform(
        self, df: pd.DataFrame, counts: np.ndarray | None, rows: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        num = self._matrix(df)
        if counts is not None:
            # Count in memory order first. In a single block these upper bounds often
            # rule out every column without having to read a wide array column by column.
            numbers = num[:, :len(self.numeric_idx_)]
            if len(df) == rows:
                bounds = [self.ranges_.get(i, (-np.inf, np.inf))[:2] for i in self.numeric_idx_]
                low, high = np.asarray(bounds).T
                below = (numbers < low).sum(axis=0, dtype=np.int32)
                above = (numbers > high).sum(axis=0, dtype=np.int32)
                columns = np.flatnonzero(np.maximum(below, above) >= max(10, 0.05 * len(df)))
            else:
                columns = range(len(self.numeric_idx_))
            for j in columns:
                self._count_range(counts, self.numeric_idx_[j], numbers[:, j])
        missing = np.where(np.isfinite(num[:, self.missing_pos_]), -1.0, 1.0)
        num = self._impute(num)
        common = num[:, self.common_idx_] if self.common_idx_ else None
        if self.numeric_scaler in ("quantile", "midrank"):
            out = np.empty_like(num)
            m = self.quantiles_.shape[1] if num.shape[1] else 0
            midrank = self.numeric_scaler == "midrank"
            eps = 0.5 / max(m, 1) if midrank else 1e-7
            ranked = num.shape[1] if self.onehot_ranked_ else len(self.numeric_idx_)
            if not self.steps_:  # after loading, or of a version before 0.24
                self._set_steps()
            out[:, ranked:] = num[:, ranked:]  # one-hot columns stay as they are
            for j in range(num.shape[1]):
                if self.constant_[j]:
                    out[:, j] = 0.0
                if self.constant_[j] or j >= ranked:
                    continue
                last, *first = self.steps_[j]
                u = np.interp(num[:, j], *last)  # equal values: the last rank
                if midrank:  # and, from the other end, the first
                    u = 0.5 * (u + 1.0 - np.interp(-num[:, j], *first[0]))
                out[:, j] = _normal_ppf(np.clip(u, eps, 1.0 - eps))
            num = out
        elif self.numeric_scaler in ("standard", "robust"):
            num = (num - self.center_) / self.scale_
        elif self.numeric_scaler == "rssc":
            with np.errstate(over="ignore"):
                num = np.clip(self.factors_ * (num - self.center_), -1e100, 1e100)  # is squared
            num = num / np.sqrt(1.0 + (num / 3.0) ** 2)
        if common is not None:
            common = (common - self.common_center_) / self.common_scale_
            # Unlike the default scaler, this one is unbounded: a corrupt value must
            # not overflow float32 in the network.
            num[:, self.common_idx_] = np.clip(common, -_COMMON_LIMIT, _COMMON_LIMIT)
        if self.missing_pos_:  # not scaled: the default scaler would make them outliers
            num = np.concatenate([num, missing], axis=1)

        x_cat = np.zeros((df.shape[0], len(self.embed_pos_)), dtype=np.int64)
        for out_col, pos in enumerate(self.embed_pos_):
            x_cat[:, out_col] = self._category_codes(df, pos)
        return num.astype(np.float32), x_cat

    def fit_transform(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        return self.fit(X).transform(X)

    def transform_width(self) -> tuple[int, int]:
        """Column counts of ``transform``'s ``(x_num, x_cat)`` outputs."""
        n_num = len(self.numeric_idx_) + sum(
            1 if len(self.categories_[pos]) == 2 else len(self.categories_[pos])
            for pos in self.onehot_pos_
        )
        return n_num + len(self.missing_pos_), len(self.embed_pos_)

    def numeric_chunk_sizes(self) -> list[int]:
        """Coordinate widths for each feature represented in ``x_num``.

        Raw numeric features occupy one coordinate each. A one-hot categorical
        feature occupies its full block (or one coordinate for the binary
        +/-1 representation), which lets TabM initialize one shared adapter
        scalar for the whole feature representation. A category column with
        only missing values occupies none and is left out.
        """
        onehot = [
            1 if len(self.categories_[pos]) == 2 else len(self.categories_[pos])
            for pos in self.onehot_pos_
        ]
        sizes = [size for size in onehot if size]
        return [1] * len(self.numeric_idx_) + sizes + [1] * len(self.missing_pos_)

    def numeric_sources(self) -> list[str]:
        """The input column behind every coordinate of ``x_num``."""
        names = [self.feature_names_in_[i] for i in self.numeric_idx_]
        onehot = [
            self.feature_names_in_[self.categorical_idx_[pos]]
            for pos in self.onehot_pos_
            for _ in range(1 if len(self.categories_[pos]) == 2 else len(self.categories_[pos]))
        ]
        return names + onehot + [names[j] for j in self.missing_pos_]

    def _resolve_cat_split(self) -> None:
        """Which categorical columns are one-hot vs embedding-encoded."""
        n_cats = len(self.categories_)
        if self.cat_encoding == "embedding":
            self.onehot_pos_: list[int] = []
        elif self.cat_encoding == "onehot":
            self.onehot_pos_ = list(range(n_cats))
        else:  # hybrid (RealMLP-TD): small cardinalities are one-hot
            self.onehot_pos_ = [
                pos
                for pos in range(n_cats)
                if len(self.categories_[pos]) <= self.onehot_max_categories
            ]
        onehot = set(self.onehot_pos_)
        self.embed_pos_ = [pos for pos in range(n_cats) if pos not in onehot]
        # +1 reserves index 0 for unknown (and missing, unless it is a category).
        self.cat_cardinalities_ = [
            len(self.categories_[pos]) + 1 for pos in self.embed_pos_
        ]

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _as_frame(self, X: Any, *, fitting: bool = False) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        former = not self.times_in_seconds_  # fitted before 0.17, on columns read this way
        arr = np.asarray(X) if former else as_matrix(X)
        if arr.ndim != 2:
            records = isinstance(X, dict) or arr.dtype.names or (
                isinstance(X, list) and X and isinstance(X[0], dict)
            )
            hint = "For one row use X.reshape(1, -1) or X.iloc[[i]]"
            if records:
                hint = "Use pd.DataFrame(X)"
            raise ValueError(f"X must be 2-D, got shape {arr.shape}. {hint}")
        if arr.dtype == object and not former:
            # Such as df.to_numpy() of mixed columns: each gets its own dtype back. A
            # pd.NA among numbers would prevent that.
            cells = np.where(pd.isna(arr), None, arr)
            df = pd.DataFrame(cells).infer_objects()
            if not self.exact_values_:
                return df
            if self.same_values_:
                # Inference can promote integers to floats beside a fraction or a gap.
                # Keep category keys and never infer narrow precision from object cells.
                cats = self.categorical_idx_ if not fitting else (
                    [] if isinstance(self.categorical_features, str)
                    else self._resolve_categorical(df)
                )
                for i, dtype in enumerate(df.dtypes):
                    if dtype.kind == "f" and (i in cats or dtype.itemsize < 8):
                        df[i] = cells[:, i]
                return df
            for i, dtype in enumerate(df.dtypes):
                if dtype.kind != "f" or not df[i].isna().any():
                    continue
                # A float cannot hold every integer above 2**53. Restore
                # just these columns from the cells before inference.
                values = cells[:, i]
                whole = [int(v) for v in values if isinstance(v, int | np.integer)]
                if max(map(abs, whole), default=0) <= 2**53:
                    continue
                if pd.api.types.infer_dtype(values) == "integer":
                    df[i] = pd.array(values, dtype="UInt64" if max(whole) >= 2**63 else "Int64")
                elif not fitting or not isinstance(self.categorical_features, str):
                    # With fractions too, object is exact but would make
                    # 'auto' take a numeric column for a category.
                    df[i] = values
            return df
        return pd.DataFrame(arr, copy=False)

    def _fit_frame(self, X: Any) -> pd.DataFrame:
        self.times_in_seconds_ = self.exact_values_ = self.same_values_ = True
        X = as_table(X)
        df = self._as_frame(X, fitting=True)
        self.fitted_dataframe_ = isinstance(X, pd.DataFrame)
        self.feature_names_in_ = [str(c) for c in df.columns]
        self.n_features_in_ = df.shape[1]

        cat_idx = self._resolve_categorical(df)
        self.categorical_idx_ = sorted(cat_idx)
        self.numeric_idx_ = [i for i in range(df.shape[1]) if i not in cat_idx]
        dtypes = list(df.dtypes)
        self.dates_, self.held_, self.ranges_ = [], {}, {}
        for i in self.numeric_idx_:
            dtype = dtypes[i]
            if dtype.kind == "O":
                dtype = _typed(df.iloc[:, i]).dtype
            if dtype.kind in "mM":
                self.dates_.append(i)
            elif (precision := _precision(dtype)) is not None:
                self.held_[i] = precision.name
        self.decimal_categories_ = [
            i for i in self.categorical_idx_ if dtypes[i].kind == "O"
            and pd.api.types.infer_dtype(df.iloc[:, i]) not in _HASH_SAFE_OBJECTS
            and any(isinstance(v, Decimal) for v in df.iloc[:, i])
        ]
        return df

    def _restore_types(self, meta: dict[str, Any]) -> None:
        self.times_in_seconds_ = meta.get("times_in_seconds", False)
        self.exact_values_ = meta.get("exact_values", False)
        self.same_values_ = meta.get("same_values", False)
        if self.same_values_:
            self.dates_ = meta["dates"]
            self.decimal_categories_ = meta["decimal_categories"]
            self.held_ = {int(i): held for i, held in meta.get("held", {}).items()}
        self.blank_share_ = {int(i): v for i, v in meta.get("blank_share", {}).items()}
        self.ranges_ = {int(i): v for i, v in meta.get("ranges", {}).items()}

    def _record_range(self, df: pd.DataFrame, i: int, finite: np.ndarray) -> None:
        kind = _typed(df.iloc[:, i]).dtype.kind if i in self.dates_ else "f"
        self.blank_share_[i] = 1 - finite.size / len(df)
        self.ranges_[i] = (float(finite.min()), float(finite.max()), finite.size, kind)

    def _range_counts(self, rows: int) -> np.ndarray | None:
        if rows < 10 or not self.ranges_ or validating.get():
            return None
        return np.zeros((self.n_features_in_, 3), dtype=np.int64)

    def _count_range(self, counts: np.ndarray, i: int, values: np.ndarray) -> None:
        if i not in self.ranges_:
            return
        low, high, _, _ = self.ranges_[i]
        finite = np.isfinite(values)
        counts[i, 2] += np.count_nonzero(finite)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            for side, end, beyond in ((0, low, np.less), (1, high, np.greater)):
                rounded = np.float32(end)
                gap = abs(float(np.spacing(rounded)))
                limit = end + gap if side else end - gap
                outside = beyond(values, limit) & finite
                if outside.any():
                    counts[i, side] += np.count_nonzero(
                        beyond(values[outside].astype(np.float32), rounded)
                    )

    def _warn_range(self, counts: np.ndarray | None, rows: int) -> None:
        if counts is None:
            return
        hits = []
        for i, (low, high, n, kind) in self.ranges_.items():
            below, above, m = map(int, counts[i])
            k = max(below, above)
            if k < 10 or k < 0.05 * rows:
                continue
            # If shuffled together, the k most extreme rows would all be prediction
            # rows with at most this probability, allowing for both ends of every column.
            if 2 * len(self.numeric_idx_) * (m / (m + n)) ** k >= 1e-6:
                continue
            end = high if above > below else low
            if kind == "M":
                value = str(np.datetime64(round(end), "s")).removesuffix("T00:00:00")
            elif kind == "m":
                try:
                    value = str(pd.to_timedelta(end, unit="s"))
                except OverflowError:
                    value = f"{end / 86400:g} days"
            else:
                value = str(end).removesuffix(".0") if end.is_integer() else f"{end:.6g}"
            share = f"{100 * k / rows:.1f}".removesuffix(".0") + "%"
            hits.append((k, self.feature_names_in_[i], share, "above" if above > below else "below",
                         value))
        if not hits:
            return
        hits.sort(key=lambda hit: -hit[0])
        _, name, share, side, value = hits[0]
        which = "largest" if side == "above" else "smallest"
        message = (
            f"in {share} of the {rows} rows, column {name!r} is {side} its {which} value "
            f"in `fit` ({value})."
        )
        if len(hits) > 1:
            message += " Also " + " and ".join(
                f"{name!r} ({share}, {side} {value})" for _, name, share, side, value in hits[1:3]
            )
            if len(hits) > 3:
                message += f", and {len(hits) - 3} more column" + ("s" if len(hits) > 4 else "")
            message += "."
        warn(
            message + " Models know little about such rows: expect a larger loss than in "
            "validation. If this is a surprise, check the unit of the column",
            topic="numbers beyond the range of fit",
        )

    def _transform_frame(self, X: Any) -> pd.DataFrame:
        if self.same_values_ or self.fitted_dataframe_:
            X = as_table(X, same_values=self.same_values_)
        df = self._as_frame(X)
        self._check_columns(X, df)
        return df

    def _check_columns(self, X: Any, df: pd.DataFrame) -> None:
        if isinstance(X, pd.DataFrame) and self.fitted_dataframe_:
            names = [str(c) for c in df.columns]
            if names != self.feature_names_in_:
                fitted, given = Counter(self.feature_names_in_), Counter(names)
                details = []
                for what, diff in (("missing", fitted - given), ("unexpected", given - fitted)):
                    if diff:
                        details.append(f"{what} {list(diff)[:5]}")
                reason = ", ".join(details) or "only the order differs"
                raise ValueError(
                    f"DataFrame columns must match the fitted names and order: {reason}"
                )
        if df.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {df.shape[1]} features, expected {self.n_features_in_}"
            )
        for i in self.dates_:
            col = _typed(df.iloc[:, i])
            if col.dtype.kind in "mM" or col.isna().all():
                continue
            name = self.feature_names_in_[i]
            if not pd.api.types.is_numeric_dtype(col.dtype) and not object_numbers(
                col.dropna().to_numpy()
            ):
                raise ValueError(
                    f"column {name!r} held dates or durations in `fit`, and it holds "
                    f"{col.dropna().iloc[0]!r}. Convert with pd.to_datetime or pd.to_timedelta"
                )
            warn(
                f"column {name!r} held dates or durations in `fit`. Plain numbers are read as "
                "seconds, for dates since 1970. For milliseconds use "
                'pd.to_datetime(column, unit="ms")',
                topic=f"numbers for dates in {name!r}",
            )
        if len(df) >= _ENOUGH_ROWS:
            for pos, (i, keys) in enumerate(self._categories()):
                keys = keys + self.rare_keys_.get(pos, [])
                self._check_categories(df.iloc[:, i], i, keys)
            if self.blank_share_:
                # Almost every column has a number in the first row, which is fast to read.
                first = self._numbers(df.iloc[:1])[0]
                for j in np.flatnonzero(~np.isfinite(first)):
                    self._check_blank(df, self.numeric_idx_[j])

    def _check_blank(self, df: pd.DataFrame, i: int) -> None:
        """A column of numbers can arrive without any, such as after a join that found nothing."""
        share = self.blank_share_.get(i, 1.0)
        if share ** len(df) < 1e-6 and not np.isfinite(_numeric_column(df.iloc[:, i])).any():
            what = f"is blank in all {len(df)} rows"
            if df.iloc[:, i].notna().any():
                what = f"has no finite number in any of its {len(df)} rows"
            warn(
                f"column {self.feature_names_in_[i]!r} {what}, so it tells "
                f"the model nothing. In `fit`, {100 * (1 - share):.3g}% of the rows had a number. "
                "Check the file or the join that it comes from",
                topic=f"blank column {self.feature_names_in_[i]!r}",
            )

    def _categories(self) -> Iterator[tuple[int, list[str]]]:
        """The position and the categories of each categorical column."""
        return zip(self.categorical_idx_, self.categories_, strict=True)

    def _check_categories(self, col: pd.Series, i: int, keys: list[str]) -> None:
        """A column can arrive in a form that has none of its categories, such as Yes for yes."""
        name = self.feature_names_in_[i]
        mapping = dict.fromkeys(keys, 1)
        for part in (col.iloc[:1000], col):  # the first rows decide almost always
            part = part[part.notna()]
            if self._codes(part, i, mapping, 0).any():
                return
        if len(part) >= _ENOUGH_ROWS:
            new, old = _cat_key(part.iloc[0]), next((k for k in keys if k != _MISSING), None)
            warn(
                f"no row of column {name!r} has a category that `fit` saw, so it tells the model "
                f"nothing: here it holds, for example, {new!r}, in `fit` {old!r}",
                topic=f"unknown categories of {name!r}",
            )

    def _resolve_categorical(self, df: pd.DataFrame) -> set[int]:
        spec = self.categorical_features
        if isinstance(spec, str) and spec == "auto":
            # dtype-API detection, not string matching: pandas 3 renamed the
            # default string dtype to ``str``. Dates, durations and columns
            # of Decimals (which pandas stores as objects) are numbers.
            types = pd.api.types
            found = {
                i
                for i, dtype in enumerate(df.dtypes)
                if types.is_bool_dtype(dtype)
                or not (types.is_numeric_dtype(dtype) or dtype.kind in "mM")
            }
            for i in sorted(found):
                cells = df.iloc[:, i].dropna()
                if cells.dtype == object and len(cells) and (
                    types.infer_dtype(cells) == "decimal" or (
                        not self.fitted_dataframe_ and object_numbers(cells.to_numpy())
                        and any(isinstance(v, (Decimal, np.float16, np.float32)) for v in cells)
                    )
                ):
                    found.remove(i)
                elif _holds_dates(cells):
                    warn(
                        f"column {str(df.columns[i])!r} holds dates that are not of a date "
                        "dtype: each is a category, which says nothing of those to come. Convert "
                        "it with pd.to_datetime, which reads 5.3. as May 3 without dayfirst=True "
                        "(periods: .dt.to_timestamp()). Or, to keep the categories, name it in "
                        "categorical_features together with all others",
                    )
                elif cells.dtype == object and len(cells) and object_numbers(cells.to_numpy()):
                    name = str(df.columns[i])
                    warn(
                        f"column {name!r} holds numbers as Python objects, such as "
                        f"{cells.iloc[0]!r}. Each is a category. Convert it with .astype(float). "
                        'If these are codes, .astype("category") keeps them',
                        topic=f"numbers as objects in {name!r}",
                    )
                elif not isinstance(cells.dtype, pd.CategoricalDtype) and (
                    example := _number_as_text(cells, len(df))
                ) is not None:
                    name = str(df.columns[i])
                    warn(
                        f"column {name!r} holds what looks like numbers, as text, such as "
                        f"{example!r}: each is a category, which says nothing of other values. "
                        "Convert it: read_csv has thousands=, decimal= and na_values=, and "
                        'pd.to_numeric(errors="coerce") needs separators and signs such as $ or % '
                        'removed. If these are codes, .astype("category") keeps them',
                        topic=f"numbers as text in {name!r}",
                    )
            return found
        if spec is None:
            return set()
        if isinstance(spec, str) or not np.iterable(spec):
            raise ValueError(
                f"categorical_features must be 'auto', None or a list of columns, got {spec!r}"
            )
        items, names = list(spec), [str(c) for c in df.columns]
        n = len(names)
        if items and all(isinstance(item, bool | np.bool_) for item in items):
            if len(items) != n:
                raise ValueError(
                    f"categorical_features is a mask of {len(items)} entries for {n} columns"
                )
            return {i for i, chosen in enumerate(items) if chosen}
        idx: set[int] = set()
        for item in items:
            if isinstance(item, str):
                if item not in names:
                    raise ValueError(f"categorical feature {item!r} not in columns")
                check_one_column(names, item)
                idx.add(names.index(item))
            elif isinstance(item, bool) or not isinstance(item, _NUMBERS) or item % 1 != 0:
                raise ValueError(
                    f"categorical_features takes column names, positions or a mask, got {item!r}"
                )
            else:
                idx.add(int(item))
        beyond = sorted(i for i in idx if not -n <= i < n)
        if beyond:
            raise IndexError(f"categorical_features {beyond} do not exist in {n} columns")
        return {i % n for i in idx}

    def _numbers(self, df: pd.DataFrame) -> np.ndarray:
        every = self.numeric_idx_ == list(range(df.shape[1]))
        block = df if every else df.iloc[:, self.numeric_idx_]  # iloc would copy an array
        dtypes = list(block.dtypes)
        special = [j for j, t in enumerate(dtypes) if t.kind in "mM" or (
            self.same_values_ and t.kind == "O"
        )]
        if not special:
            out = _as_float(block)
        elif not self.times_in_seconds_:
            return block.to_numpy(dtype=np.float64, copy=True)
        else:
            out = np.empty(block.shape, dtype=np.float64)
            rest = [j for j in range(block.shape[1]) if j not in special]
            out[:, rest] = _as_float(block.iloc[:, rest])
            for j in special:
                col = block.iloc[:, j]
                out[:, j] = (_numeric_column(col) if self.same_values_
                             else _seconds(col, exact=self.exact_values_))
        if self.same_values_:
            # As `fit` had the same numbers: a narrow cell is a decimal, such as 0.1, unless `fit`
            # had the column in this type. Then the cells of every other type are rounded to it.
            held = [self.held_.get(i) for i in self.numeric_idx_]
            narrow = [None if j in special else _precision(t) for j, t in enumerate(dtypes)]
            for dtype in (np.dtype(np.float16), np.dtype(np.float32)):
                short = [j for j, t in enumerate(narrow) if t == dtype and held[j] != dtype.name]
                if short:
                    out[:, short] = _short_keys(out[:, short].ravel(), dtype).reshape(len(out), -1)
                for j in [j for j, t in enumerate(narrow) if held[j] == dtype.name and t != dtype]:
                    with np.errstate(over="ignore", under="ignore"):
                        cells = out[:, j].astype(dtype).astype(float)
                    out[:, j] = np.where(np.isfinite(cells), cells, out[:, j])
        return out

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Raw numeric columns, plus the one-hot-encoded categorical columns
        — appended before scaling so the scaler sees them, like RealMLP."""
        parts: list[np.ndarray] = []
        if self.numeric_idx_:
            parts.append(self._numbers(df))
        if self.onehot_pos_:
            parts.append(self._onehot_block(df))
        if not parts:
            return np.zeros((df.shape[0], 0), dtype=np.float64)
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)

    def _codes(self, col: pd.Series, i: int, mapping: dict[str, int], default: int) -> np.ndarray:
        return _lookup_codes(col, mapping, default, same_values=self.same_values_,
                             decimal=i in self.decimal_categories_)

    def _category_codes(self, df: pd.DataFrame, pos: int) -> np.ndarray:
        mapping = {key: k + 1 for k, key in enumerate(self.categories_[pos])}
        default = 0
        if pos in self.rare_keys_:
            # Exact keys must win over numeric aliases (e.g. 1 and True).
            rare = self.rare_keys_[pos]
            merged = mapping[rare[0]]
            for key in rare:
                mapping[key] = merged
            if pos in self.unseen_rare_:
                default = merged
            mapping.setdefault(_MISSING, 0)
        col = df.iloc[:, self.categorical_idx_[pos]]
        return self._codes(col, self.categorical_idx_[pos], mapping, default)

    def _onehot_block(self, df: pd.DataFrame) -> np.ndarray:
        n = df.shape[0]
        blocks: list[np.ndarray] = []
        for pos in self.onehot_pos_:
            cats = self.categories_[pos]
            idx = self._category_codes(df, pos) - 1
            onehot = np.zeros((n, len(cats)), dtype=np.float64)
            known = idx >= 0  # the rest stays all-zeros
            onehot[np.nonzero(known)[0], idx[known]] = 1.0
            if len(cats) == 2:
                # Binary: one ±1 feature; 0 keeps encoding missing/unknown.
                onehot = onehot[:, 0:1] - onehot[:, 1:2]
            blocks.append(onehot)
        return np.concatenate(blocks, axis=1)

    def _impute(self, num: np.ndarray) -> np.ndarray:
        mask = ~np.isfinite(num)
        if mask.any():
            num[mask] = np.broadcast_to(self.medians_, num.shape)[mask]
        return num

    # ------------------------------------------------------------------ #
    # Serialization (JSON + arrays; no pickle)
    # ------------------------------------------------------------------ #
    def get_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        meta: dict[str, Any] = {
            "numeric_scaler": self.numeric_scaler,
            "max_quantiles": self.max_quantiles,
            "cat_encoding": self.cat_encoding,
            "onehot_max_categories": self.onehot_max_categories,
            "numeric_missing": self.numeric_missing,
            "cat_missing": self.cat_missing,
            "cat_min_count": self.cat_min_count,
            "rare_keys": self.rare_keys_,
            "unseen_rare": self.unseen_rare_,
            "missing_pos": self.missing_pos_,
            "common_idx": self.common_idx_,
            "common_center": self.common_center_ if self.common_idx_ else 0.0,
            "common_scale": self.common_scale_ if self.common_idx_ else 1.0,
            "feature_names_in": self.feature_names_in_,
            "fitted_dataframe": self.fitted_dataframe_,
            "times_in_seconds": self.times_in_seconds_,
            "exact_values": self.exact_values_,
            "same_values": self.same_values_,
            "dates": self.dates_,
            "decimal_categories": self.decimal_categories_,
            "held": self.held_,
            "blank_share": self.blank_share_,
            "ranges": self.ranges_,
            "onehot_ranked": self.onehot_ranked_,
            "n_features_in": self.n_features_in_,
            "numeric_idx": self.numeric_idx_,
            "categorical_idx": self.categorical_idx_,
            "categories": self.categories_,
        }
        arrays: dict[str, np.ndarray] = {"medians": self.medians_}
        if self.numeric_scaler in ("quantile", "midrank"):
            arrays["quantiles"] = self.quantiles_
            arrays["constant"] = self.constant_
        elif self.numeric_scaler in ("standard", "robust"):
            arrays["center"] = self.center_
            arrays["scale"] = self.scale_
        elif self.numeric_scaler == "rssc":
            arrays["center"] = self.center_
            arrays["factors"] = self.factors_
        return meta, arrays

    @classmethod
    def from_state(
        cls, meta: dict[str, Any], arrays: dict[str, np.ndarray]
    ) -> TabularPreprocessor:
        pre = cls(
            numeric_scaler=meta["numeric_scaler"],
            max_quantiles=meta["max_quantiles"],
            cat_encoding=meta.get("cat_encoding", "embedding"),
            onehot_max_categories=meta.get("onehot_max_categories", 9),
            numeric_missing=meta.get("numeric_missing", "impute"),
            cat_missing=meta.get("cat_missing", "unknown"),
            cat_min_count=meta.get("cat_min_count"),
        )
        pre.rare_keys_ = {int(k): v for k, v in meta.get("rare_keys", {}).items()}
        pre.unseen_rare_ = [int(i) for i in meta.get("unseen_rare", [])]
        pre.missing_pos_ = [int(i) for i in meta.get("missing_pos", [])]
        pre.common_idx_ = [int(i) for i in meta.get("common_idx", [])]
        pre.common_center_ = float(meta.get("common_center", 0.0))
        pre.common_scale_ = float(meta.get("common_scale", 1.0))
        pre.feature_names_in_ = list(meta["feature_names_in"])
        pre.fitted_dataframe_ = meta.get(
            "fitted_dataframe",
            pre.feature_names_in_ != [str(i) for i in range(meta["n_features_in"])]
        )
        pre._restore_types(meta)
        pre.onehot_ranked_ = meta.get("onehot_ranked", True)
        pre.n_features_in_ = int(meta["n_features_in"])
        pre.numeric_idx_ = [int(i) for i in meta["numeric_idx"]]
        pre.categorical_idx_ = [int(i) for i in meta["categorical_idx"]]
        pre.categories_ = [list(c) for c in meta["categories"]]
        pre._resolve_cat_split()
        pre.medians_ = np.asarray(arrays["medians"], dtype=np.float64)
        if pre.numeric_scaler in ("quantile", "midrank"):
            pre.quantiles_ = np.asarray(arrays["quantiles"], dtype=np.float64)
            pre.constant_ = np.asarray(arrays["constant"], dtype=bool)
        elif pre.numeric_scaler in ("standard", "robust"):
            pre.center_ = np.asarray(arrays["center"], dtype=np.float64)
            pre.scale_ = np.asarray(arrays["scale"], dtype=np.float64)
        elif pre.numeric_scaler == "rssc":
            pre.center_ = np.asarray(arrays["center"], dtype=np.float64)
            pre.factors_ = np.asarray(arrays["factors"], dtype=np.float64)
        return pre
