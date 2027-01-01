"""Raw columns -> discrete token slots, for models that generate rows.

Every column becomes one or more slots of about ``max_tokens`` values, most
significant first, so a model can predict a value coarse-to-fine:

* categories: one slot, or the digits of their rank in alphabetical order;
* numeric columns with few distinct values: one slot;
* numbers with a short decimal form (``37.4``, ``152300``): groups of decimal
  digits, so ``12.3`` and ``312.3`` share their last slot;
* other numbers: a quantile bin, then a sub-bin within it.

Missing is a value of its own when the fitting rows contain it. Code 0 means
"never seen in fitting" and carries no information.

With ``exact_numbers``, a numeric column whose values hardly repeat is one slot of
quantile bins, and the float block holds the number itself, as for every numeric column
with one slot and more than two values. A column with several slots never does: the
number would give away the next slot.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import suppress
from typing import Any

import numpy as np
import pandas as pd

from masamlp.data.preprocessing import (
    TabularPreprocessor,
    _as_float,
    _fit_categories,
    _nearest,
    _numeric_column,
    _seconds,
    _spellings,
)

_MAX_DECIMALS = 4
_COARSE_BINS = 64
_FINE_BINS = 16
_TAIL_POINTS = 64
_ROWS_PER_VALUE = 20  # with fewer, a column's values do not repeat enough to be tokens
_INTEGER = re.compile(r"u?int\d+", re.IGNORECASE)  # not Sparse[int64] or int64[pyarrow]


class FieldTokenizer(TabularPreprocessor):
    """``transform`` returns ``(float block, (n, n_slots) codes)``. The block has one
    column per entry of ``slot_centers_`` that is not ``None``, none without
    ``exact_numbers``."""

    exact_numbers = False  # absent from pickles of 0.16
    edges_: dict[int, np.ndarray] = {}  # and of 0.23

    def __init__(
        self,
        categorical_features: str | list[int] | list[str] | list[bool] | None = "auto",
        max_tokens: int = 256,
        exact_numbers: bool = False,
    ) -> None:
        super().__init__("none", categorical_features)
        self.max_tokens = max_tokens
        self.exact_numbers = exact_numbers

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, X: Any) -> FieldTokenizer:
        df = self._fit_frame(X)
        self.dtypes_ = [str(dtype) for dtype in df.dtypes]
        categorical = set(self.categorical_idx_)
        self.columns_, self.blank_share_ = [], {}
        for i in range(df.shape[1]):
            if i in categorical:
                self.columns_.append(self._fit_categorical(df.iloc[:, i]))
                continue
            values = self._numeric(df, i)
            self.columns_.append(self._fit_numeric(values, df, i))
        for i in self.numeric_idx_:
            # Digits hold at most four decimals of a second.
            if self.dtypes_[i] == "timedelta64[ns]" and self.columns_[i]["kind"] != "digits":
                ticks = df.iloc[:, i].to_numpy()
                if (ticks[~np.isnat(ticks)].view(np.int64) % 1000).any():
                    self.columns_[i]["nanoseconds"] = True
        self._set_sizes()
        return self

    def _set_sizes(self) -> None:
        self.edges_ = {}  # with every spelling of a number on the side of its cell
        for i, col in enumerate(self.columns_):
            if self.same_values_ and col["kind"] == "cells":
                edges = np.asarray(col["edges"])
                # Such a cell holds one value, and its second edge is no number of the data.
                second = np.r_[False, np.nextafter(edges[:-1], np.inf) == edges[1:]]
                low, high = _spellings(edges[~second])
                edges[second] = np.nextafter(high[(np.cumsum(~second) - 1)[second]], np.inf)
                edges[~second] = low
                self.edges_[i] = edges
        self.field_slots_ = [len(col["parts"]) for col in self.columns_]
        # One extra code for "missing" where it was seen, one for "unseen" (0).
        self.cat_cardinalities_ = [
            len(part) + int(col["missing"]) + 1 for col in self.columns_ for part in col["parts"]
        ]
        # Slots with an exact number: the scaled number that each code stands for.
        self.slot_centers_ = [
            col.get("centers") for col in self.columns_ for _ in col["parts"]
        ]

    def _fit_categorical(self, col: pd.Series) -> dict[str, Any]:
        keys, missing = _fit_categories(col)
        # Neighbouring keys share a first slot, so common prefixes stay together.
        bases: list[int] = []
        while len(keys) > self.max_tokens ** (len(bases) + 1):
            bases.insert(0, self.max_tokens ** (len(bases) + 1))
        return {
            "kind": "category",
            "keys": keys,
            "bases": bases,
            "parts": [np.unique(p).tolist() for p in _split(np.arange(len(keys)), bases)],
            "missing": missing,
        }

    def _fit_numeric(self, values: np.ndarray, df: pd.DataFrame, i: int) -> dict[str, Any]:
        present = np.isfinite(values)
        seen = values[present]
        if seen.size:
            self._record_range(df, i, seen)
        distinct = np.unique(seen)
        spec: dict[str, Any] = {"missing": bool((~present).any())}
        # A vocabulary the rows can support: about sqrt(n) values per slot.
        limit = int(np.clip(np.sqrt(len(seen)), 16, self.max_tokens))
        if len(distinct) <= limit:
            spec.update(kind="values", values=distinct.tolist(), bases=[],
                        parts=[list(range(len(distinct)))])
            if self.exact_numbers and len(distinct) > 2:  # two tokens need no numbers
                spec["scale"] = _scale(seen)
                spec["centers"] = _scaled(spec, distinct).tolist()
            return spec
        exact = self.exact_numbers and len(seen) < _ROWS_PER_VALUE * len(distinct)
        decimals = None if exact else _decimals(distinct)
        if decimals is not None:
            digits = np.round(distinct * 10.0**decimals).astype(np.int64)
            bases = _digit_bases(digits, limit)
            return {**spec, "kind": "digits", "decimals": decimals, "bases": bases,
                    "limits": [int(digits[0]), int(digits[-1])],
                    "parts": [np.unique(p).tolist() for p in _split(digits, bases)]}
        coarse = min(_COARSE_BINS, limit)
        fine = 1 if exact else int(np.clip(len(seen) // (_FINE_BINS * coarse), 1, _FINE_BINS))
        edges = np.quantile(seen, np.linspace(0, 1, coarse * fine + 1))
        # A value that fills whole bins (many zeros, a cap) gets a cell of its own.
        repeated = edges[1:][edges[1:] == edges[:-1]]
        edges = np.unique(np.concatenate([edges, np.nextafter(repeated, np.inf)]))
        cells = np.arange(len(edges) - 1)
        bases = [fine] if fine > 1 else []
        spec.update(kind="cells", edges=edges.tolist(), bases=bases,
                    parts=[np.unique(p).tolist() for p in _split(cells, bases)])
        ordered = np.sort(seen)
        spec["quantiles"] = _inside(spec, ordered, max(4, _FINE_BINS // fine)).tolist()
        level = _level(spec, ordered)
        spec["tails"] = [_tail(ordered[level == 0]), _tail(ordered[level == cells[-1]][::-1])]
        if self.exact_numbers and fine == 1:
            spec["scale"] = _scale(seen)
            level = _level(spec, seen)
            counts = np.bincount(level, minlength=len(cells))
            total = np.bincount(level, _scaled(spec, seen), minlength=len(cells))
            empty = _scaled(spec, 0.5 * edges[:-1] + 0.5 * edges[1:])
            centers = np.where(counts > 0, total / np.maximum(counts, 1), empty)
            spec["centers"] = centers.tolist()
        return spec

    # ------------------------------------------------------------------ #
    # Encoding and decoding
    # ------------------------------------------------------------------ #
    def _categories(self) -> Iterator[tuple[int, list[str]]]:
        return ((i, c["keys"]) for i, c in enumerate(self.columns_) if c["kind"] == "category")

    def transform(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        df = self._transform_frame(X)
        counts = self._range_counts(len(df))
        slots, numbers = [], []
        for i, spec in enumerate(self.columns_):
            if spec["kind"] == "category":
                present = df.iloc[:, i].notna().to_numpy()
                mapping = {key: k for k, key in enumerate(spec["keys"])}
                level = self._codes(df.iloc[:, i], i, mapping, -1)
                known = level >= 0
            else:
                values = self._numeric(df, i)
                if counts is not None:
                    self._count_range(counts, i, values)
                present = known = np.isfinite(values)
                read = {**spec, "edges": self.edges_[i]} if i in self.edges_ else spec
                level = _level(read, np.where(present, values, 0.0))
                if "centers" in spec:
                    if spec["kind"] == "values":  # a number new to it reads as the closest one
                        values = np.asarray(spec["values"])[level]
                    values = np.where(present, values, spec["scale"][0])
                    numbers.append(_scaled(spec, values))
            for base, observed in zip([*spec["bases"], 1], spec["parts"], strict=True):
                part, level = level // base, level % base
                code = np.zeros_like(part)
                if observed:
                    # A number outside the fitted values takes a close one: below
                    # or above its unseen leading digits, the rest is the largest
                    # or smallest possible.
                    code = _nearest(observed, part) + 1
                    taken = np.asarray(observed)[code - 1]
                    level = np.where(taken < part, base - 1, np.where(taken > part, 0, level))
                missing = len(observed) + 1 if spec["missing"] else 0
                slots.append(np.where(present, np.where(known, code, 0), missing))
        n = df.shape[0]
        self._warn_range(counts, n)
        codes = np.stack(slots, axis=1) if slots else np.zeros((n, 0))
        block = np.stack(numbers, axis=1) if numbers else np.zeros((n, 0))
        return block.astype(np.float32), codes.astype(np.int64, copy=False)

    def decode(self, codes: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
        """Rows with the given codes; ``rng`` places values inside quantile bins."""
        out = []
        start = 0
        for spec, width, dtype in zip(self.columns_, self.field_slots_, self.dtypes_, strict=True):
            block = codes[:, start : start + width]
            start += width
            missing = block[:, 0] == 0
            if spec["missing"]:
                missing |= block[:, 0] == len(spec["parts"][0]) + 1
            level = np.zeros(len(block), dtype=np.int64)
            for part, observed, scale in zip(
                block.T, spec["parts"], [*spec["bases"], 1], strict=True
            ):
                if observed:
                    level += np.asarray(observed)[np.clip(part - 1, 0, len(observed) - 1)] * scale
            values = _value(spec, level, missing, rng)
            if dtype == "boolean" or (dtype == "bool" and not missing.any()):
                values = values == "True" if spec["kind"] == "category" else values != 0
                if dtype == "boolean":  # a type that can hold missing cells
                    values = pd.array(values, dtype="boolean")
                    values[missing] = pd.NA
            elif spec["kind"] != "category" and _INTEGER.fullmatch(dtype):
                # In a model of 0.16, new digits can lie outside the range of a small type.
                limits = np.iinfo(dtype.lower())
                values = np.clip(np.rint(values), limits.min, limits.max)
                if not missing.any():
                    values = values.astype(dtype.lower())
            elif (
                self.times_in_seconds_
                and spec["kind"] != "category"
                and dtype.startswith(("datetime64", "timedelta64"))
            ):
                convert = pd.to_datetime if dtype.startswith("datetime") else pd.to_timedelta
                values = pd.Series(convert(values, unit="s"))
                if not spec.get("nanoseconds", False):
                    values = values.dt.round("us")
                if "," in dtype:  # a time zone
                    values = values.dt.tz_localize("UTC")
                with suppress(TypeError):  # the text of some zones is no name: UTC
                    values = values.astype(dtype)
            out.append(pd.Series(values))
        return pd.concat(out, axis=1).set_axis(self.feature_names_in_, axis=1)

    def _numeric(self, df: pd.DataFrame, i: int) -> np.ndarray:
        col = df.iloc[:, i]
        if self.same_values_:
            return _numeric_column(col)
        if col.dtype.kind in "mM" and self.times_in_seconds_:
            return _seconds(col, exact=self.exact_values_)
        values = _as_float(df.iloc[:, [i]])[:, 0]
        dtype = getattr(col.dtype, "numpy_dtype", col.dtype)  # also pandas' Float32
        if dtype in (np.float32, np.float16):
            # 37.4 stored as float32 is 37.4000015...; its digits are what matter.
            digits = 6 if dtype == np.float32 else 3
            with np.errstate(divide="ignore", invalid="ignore"):
                scale = 10.0 ** (digits - np.floor(np.log10(np.abs(values))))
                rounded = np.round(values * scale) / scale
            exact = (values == np.rint(values)) & (
                np.abs(values) <= 2.0 ** (np.finfo(dtype).nmant + 1)
            )
            values = np.where(np.isfinite(rounded) & ~exact, rounded, values)
        return values

    def transform_width(self) -> tuple[int, int]:
        return sum("centers" in col for col in self.columns_), len(self.cat_cardinalities_)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def get_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        spec = self.categorical_features
        return {
            "tokenizer": True,
            "categorical_features": spec if isinstance(spec, str) or spec is None else list(spec),
            "max_tokens": self.max_tokens,
            "exact_numbers": self.exact_numbers,
            "feature_names_in": self.feature_names_in_,
            "fitted_dataframe": self.fitted_dataframe_,
            "times_in_seconds": self.times_in_seconds_,
            "exact_values": self.exact_values_,
            "same_values": self.same_values_,
            "dates": self.dates_,
            "decimal_categories": self.decimal_categories_,
            "blank_share": self.blank_share_,
            "ranges": self.ranges_,
            "columns": self.columns_,
            "dtypes": self.dtypes_,
            "categorical_idx": self.categorical_idx_,
        }, {}

    @classmethod
    def from_state(cls, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> FieldTokenizer:
        self = cls(meta["categorical_features"], meta["max_tokens"],
                   meta.get("exact_numbers", False))
        self.feature_names_in_ = list(meta["feature_names_in"])
        self.fitted_dataframe_ = meta["fitted_dataframe"]
        self._restore_types(meta)
        self.n_features_in_ = len(self.feature_names_in_)
        self.columns_ = meta["columns"]
        self.dtypes_ = list(meta["dtypes"])
        self.categorical_idx_ = list(meta["categorical_idx"])
        self.numeric_idx_ = [
            i for i in range(self.n_features_in_) if i not in self.categorical_idx_
        ]
        self._set_sizes()
        return self


def _split(level: np.ndarray, bases: list[int]) -> list[np.ndarray]:
    """``level`` as mixed-radix parts, most significant first."""
    parts = []
    for base in bases:
        parts.append(level // base)
        level = level % base
    return [*parts, level]


def _decimals(distinct: np.ndarray) -> int | None:
    """Fewest decimals that write every value exactly, if there are few."""
    size = np.abs(distinct)
    if size.max() >= 1e12:
        return None
    precision = 4 * np.finfo(np.float64).eps * size
    for decimals in range(_MAX_DECIMALS + 1):
        step = 10.0**-decimals
        if precision.max() > 0.1 * step:
            return None  # at this size, any float64 looks like a short decimal
        tolerance = np.minimum(1e-9 * size, 1e-3 * step + precision)
        if (np.abs(distinct - np.round(distinct, decimals)) <= tolerance).all():
            return decimals
    return None


def _digit_bases(digits: np.ndarray, limit: int) -> list[int]:
    """Powers of ten that cut ``digits`` into parts of at most ``limit`` values."""
    bases = []
    while len(np.unique(digits)) > limit:
        base = 10
        while len(np.unique(digits // base)) > limit:
            base *= 10
        bases.append(base)
        digits = digits % base
    return bases


def _level(spec: dict[str, Any], values: np.ndarray) -> np.ndarray:
    if spec["kind"] == "values":
        if not spec["values"]:
            return np.zeros(len(values), dtype=np.int64)
        return _nearest(spec["values"], values)
    if spec["kind"] == "digits":
        digits = np.round(np.clip(values, -1e12, 1e12) * 10.0 ** spec["decimals"])
        # Beyond the fitted range, digits stand together that no training row had so.
        # (A model of 0.16 has no limits.)
        return np.clip(digits, *spec.get("limits", (-np.inf, np.inf))).astype(np.int64)
    edges = np.asarray(spec["edges"])
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def _inside(spec: dict[str, Any], ordered: np.ndarray, n_steps: int) -> np.ndarray:
    """Evenly spaced quantiles of the values in every bin, ``(n_bins, n_steps + 1)``. They
    lie in the bin also if it holds no value."""
    edges, level = np.asarray(spec["edges"]), _level(spec, ordered)
    bins = np.arange(len(edges) - 1)
    first = np.searchsorted(level, bins)
    last = np.searchsorted(level, bins, side="right") - 1
    rows = np.linspace(first, last, n_steps + 1, axis=1)
    values = np.interp(rows, np.arange(len(ordered)), ordered)
    return np.clip(values, edges[:-1, None], edges[1:, None])


def _tail(values: np.ndarray) -> list[list[Any]]:
    """Some of the values of an outer bin, given from its outer end inwards, and their places
    in it. The first ones are all there, the others ever further apart: evenly spaced ones
    would spread a single outlier over many rows."""
    places = np.unique(np.rint(np.geomspace(1, len(values), _TAIL_POINTS)).astype(np.int64)) - 1
    return [places.tolist(), values[places].tolist()]


def _scale(seen: np.ndarray) -> list[float]:
    """The median, and the width of the middle half of the rows; of the middle 80, 90, 98 or
    100% where one value fills the smaller ranges."""
    tail = np.array([0.25, 0.1, 0.05, 0.01, 0.0])
    width = np.quantile(seen, 1 - tail) - np.quantile(seen, tail)
    return [float(np.median(seen)), float(width[width > 0][0])]


def _scaled(spec: dict[str, Any], values: np.ndarray) -> np.ndarray:
    """Numbers between -3 and 3, as ``numeric_scaler="rssc"`` makes them."""
    middle, width = spec["scale"]
    with np.errstate(over="ignore"):
        z = np.clip((values - middle) / width, -1e100, 1e100)  # is squared
    return z / np.sqrt(1.0 + (z / 3.0) ** 2)


def _value(
    spec: dict[str, Any], level: np.ndarray, missing: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    if spec["kind"] == "category":
        n = len(spec["keys"])
        # The last value of a slot may cover fewer keys than the next slot has. Codes
        # beyond them become one of the keys that share the most leading slots.
        for base in spec["bases"][::-1] or [n + 1]:
            start = max(n - 1, 0) // base * base
            beyond = (level >= n) & (level // base == start // base)
            level = np.where(beyond, rng.integers(start, max(n, 1), len(level)), level)
        return np.array([*spec["keys"], None], dtype=object)[np.where(missing, n, level)]
    if spec["kind"] == "values":
        out = np.asarray(spec["values"] or [np.nan])[np.clip(level, 0, None)]
    elif spec["kind"] == "digits":
        if "limits" in spec:  # not in models of 0.16
            level = np.clip(level, *spec["limits"])
        out = level / 10.0 ** spec["decimals"]
    else:
        edges = np.asarray(spec["edges"])
        level = np.clip(level, 0, len(edges) - 2)
        low, high = edges[level], edges[level + 1]
        single = high == np.nextafter(low, np.inf)
        at = drawn = rng.random(len(level))
        if "quantiles" in spec:  # not in models of 0.16, which draw evenly from the bin
            quantiles = np.asarray(spec["quantiles"])
            step, at = np.divmod(at * (quantiles.shape[1] - 1), 1)
            low, high = (quantiles[level, step.astype(np.int64) + i] for i in (0, 1))
        out = np.where(single, low, low + at * (high - low))
        if "tails" in spec:
            for end, (places, values) in zip((0, len(edges) - 2), spec["tails"], strict=True):
                # Half a row beyond the outermost value counts as that value. Without it, an
                # outlier would have half of its share in the mean.
                place = drawn[level == end] * (places[-1] + 0.5) - 0.5
                out[level == end] = np.interp(place, places, values)
    return np.where(missing, np.nan, out)
