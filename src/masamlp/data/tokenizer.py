"""Raw columns -> discrete token slots, for models that generate rows.

Every column becomes one or more slots of at most ``max_tokens`` values, most
significant first, so a model can predict a value coarse-to-fine:

* categories and numeric columns with few distinct values: one slot;
* numbers with a short decimal form (``37.4``, ``152300``): groups of decimal
  digits, so ``12.3`` and ``312.3`` share their last slot;
* other numbers: a quantile bin, then a sub-bin within it.

Missing is a value of its own when the fitting rows contain it. Code 0 means
"never seen in fitting" and carries no information.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from masamlp.data.preprocessing import (
    _MISSING,
    TabularPreprocessor,
    _factorize_keys,
    _lookup_codes,
)

_MAX_DECIMALS = 4
_COARSE_BINS = 64
_FINE_BINS = 16


class FieldTokenizer(TabularPreprocessor):
    """``transform`` returns ``(empty (n, 0) float block, (n, n_slots) codes)``."""

    def __init__(
        self, categorical_features: str | list[int] | list[str] = "auto", max_tokens: int = 256
    ) -> None:
        super().__init__("none", categorical_features)
        self.max_tokens = max_tokens

    # ------------------------------------------------------------------ #
    # Fitting
    # ------------------------------------------------------------------ #
    def fit(self, X: Any) -> FieldTokenizer:
        df = self._as_frame(X)
        self.fitted_dataframe_ = isinstance(X, pd.DataFrame)
        self.feature_names_in_ = [str(c) for c in df.columns]
        self.n_features_in_ = df.shape[1]
        self.categorical_idx_ = sorted(self._resolve_categorical(df))
        self.numeric_idx_ = [i for i in range(df.shape[1]) if i not in self.categorical_idx_]
        categorical = set(self.categorical_idx_)
        self.columns_ = [
            self._fit_categorical(df.iloc[:, i])
            if i in categorical
            else self._fit_numeric(self._numeric(df, i))
            for i in range(df.shape[1])
        ]
        self._set_sizes()
        return self

    def _set_sizes(self) -> None:
        self.field_slots_ = [len(col["parts"]) for col in self.columns_]
        # One extra code for "missing" where it was seen, one for "unseen" (0).
        self.cat_cardinalities_ = [
            len(part) + int(col["missing"]) + 1 for col in self.columns_ for part in col["parts"]
        ]

    def _fit_categorical(self, col: pd.Series) -> dict[str, Any]:
        codes, keys = _factorize_keys(col)
        keys = sorted(set(keys) - {_MISSING})
        # Neighbouring keys share a first slot, so common prefixes stay together.
        base = self.max_tokens if len(keys) > self.max_tokens else None
        ranks = np.arange(len(keys))
        return {
            "kind": "category",
            "keys": keys,
            "bases": [base] if base else [],
            "parts": [np.unique(p).tolist() for p in _split(ranks, [base] if base else [])],
            "missing": bool((codes < 0).any()),
        }

    def _fit_numeric(self, values: np.ndarray) -> dict[str, Any]:
        present = np.isfinite(values)
        seen = values[present]
        distinct = np.unique(seen)
        spec: dict[str, Any] = {"missing": bool((~present).any())}
        # A vocabulary the rows can support: about sqrt(n) values per slot.
        limit = int(np.clip(np.sqrt(len(seen)), 16, self.max_tokens))
        if len(distinct) <= limit:
            return {**spec, "kind": "values", "values": distinct.tolist(), "bases": [],
                    "parts": [list(range(len(distinct)))]}
        decimals = _decimals(distinct)
        if decimals is not None:
            digits = np.round(distinct * 10.0**decimals).astype(np.int64)
            bases = _digit_bases(digits, limit)
            return {**spec, "kind": "digits", "decimals": decimals, "bases": bases,
                    "parts": [np.unique(p).tolist() for p in _split(digits, bases)]}
        coarse = min(_COARSE_BINS, limit)
        fine = int(np.clip(len(seen) // (_FINE_BINS * coarse), 1, _FINE_BINS))
        edges = np.unique(np.quantile(seen, np.linspace(0, 1, coarse * fine + 1)))
        cells = np.arange(len(edges) - 1)
        bases = [fine] if fine > 1 else []
        return {**spec, "kind": "cells", "edges": edges.tolist(), "bases": bases,
                "parts": [np.unique(p).tolist() for p in _split(cells, bases)]}

    # ------------------------------------------------------------------ #
    # Encoding and decoding
    # ------------------------------------------------------------------ #
    def transform(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        df = self._as_frame(X)
        self._check_columns(X, df)
        slots = []
        for i, spec in enumerate(self.columns_):
            if spec["kind"] == "category":
                present = df.iloc[:, i].notna().to_numpy()
                mapping = {key: k for k, key in enumerate(spec["keys"])}
                level = _lookup_codes(df.iloc[:, i], mapping, default=-1)
                known = level >= 0
            else:
                values = self._numeric(df, i)
                present = known = np.isfinite(values)
                level = _level(spec, np.where(present, values, 0.0))
            for part, observed in zip(_split(level, spec["bases"]), spec["parts"], strict=True):
                # A number outside the fitted values takes the closest one.
                code = _nearest(observed, part) + 1 if observed else np.zeros_like(part)
                missing = len(observed) + 1 if spec["missing"] else 0
                slots.append(np.where(present, np.where(known, code, 0), missing))
        n = df.shape[0]
        codes = np.stack(slots, axis=1) if slots else np.zeros((n, 0))
        return np.zeros((n, 0), dtype=np.float32), codes.astype(np.int64)

    def decode(self, codes: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
        """Rows with the given codes; ``rng`` places values inside quantile bins."""
        out: dict[str, Any] = {}
        start = 0
        for name, spec, width in zip(
            self.feature_names_in_, self.columns_, self.field_slots_, strict=True
        ):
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
            out[name] = _value(spec, level, missing, rng)
        return pd.DataFrame(out, columns=self.feature_names_in_)

    @staticmethod
    def _numeric(df: pd.DataFrame, i: int) -> np.ndarray:
        col = df.iloc[:, i]
        values = col.to_numpy(dtype=np.float64, na_value=np.nan)
        if col.dtype in (np.float32, np.float16):
            # 37.4 stored as float32 is 37.4000015...; its digits are what matter.
            digits = 6 if col.dtype == np.float32 else 3
            with np.errstate(divide="ignore", invalid="ignore"):
                scale = 10.0 ** (digits - np.floor(np.log10(np.abs(values))))
                rounded = np.round(values * scale) / scale
            values = np.where(np.isfinite(rounded), rounded, values)
        return values

    def transform_width(self) -> tuple[int, int]:
        return 0, len(self.cat_cardinalities_)

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def get_state(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        spec = self.categorical_features
        return {
            "tokenizer": True,
            "categorical_features": spec if isinstance(spec, str) or spec is None else list(spec),
            "max_tokens": self.max_tokens,
            "feature_names_in": self.feature_names_in_,
            "fitted_dataframe": self.fitted_dataframe_,
            "columns": self.columns_,
            "categorical_idx": self.categorical_idx_,
        }, {}

    @classmethod
    def from_state(cls, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> FieldTokenizer:
        self = cls(meta["categorical_features"], meta["max_tokens"])
        self.feature_names_in_ = list(meta["feature_names_in"])
        self.fitted_dataframe_ = meta["fitted_dataframe"]
        self.n_features_in_ = len(self.feature_names_in_)
        self.columns_ = meta["columns"]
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


def _nearest(sorted_values: list[Any], values: np.ndarray) -> np.ndarray:
    """Index of the closest entry of ``sorted_values``."""
    grid = np.asarray(sorted_values)
    right = np.clip(np.searchsorted(grid, values), 0, len(grid) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(values - grid[left]) <= np.abs(grid[right] - values), left, right)


def _decimals(distinct: np.ndarray) -> int | None:
    """Fewest decimals that write every value exactly, if there are few."""
    if np.abs(distinct).max() >= 1e12:
        return None
    for decimals in range(_MAX_DECIMALS + 1):
        rounded = np.round(distinct, decimals)
        if (np.abs(distinct - rounded) <= 1e-9 * np.abs(distinct)).all():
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
        return np.round(np.clip(values, -1e12, 1e12) * 10.0 ** spec["decimals"]).astype(np.int64)
    edges = np.asarray(spec["edges"])
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def _value(
    spec: dict[str, Any], level: np.ndarray, missing: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    if spec["kind"] == "category":
        keys = np.array([*spec["keys"], None], dtype=object)
        return keys[np.where(missing, len(spec["keys"]), np.clip(level, 0, len(keys) - 1))]
    if spec["kind"] == "values":
        out = np.asarray(spec["values"] or [np.nan])[np.clip(level, 0, None)]
    elif spec["kind"] == "digits":
        out = level / 10.0 ** spec["decimals"]
    else:
        edges = np.asarray(spec["edges"])
        level = np.clip(level, 0, len(edges) - 2)
        out = edges[level] + rng.random(len(level)) * (edges[level + 1] - edges[level])
    return np.where(missing, np.nan, out)
