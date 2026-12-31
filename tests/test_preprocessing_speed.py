"""Category encoding works on unique values, and gives what a loop over cells gives.

``_reference_*`` is that loop.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from numbers import Real

import numpy as np
import pandas as pd
import pytest

from masamlp.data import preprocessing
from masamlp.data.preprocessing import (
    _MISSING,
    TabularPreprocessor,
    _cat_key,
    _column_quantiles,
)


def _reference_categories(name: str) -> list[str]:
    # Equal numbers share a category, so these have fewer than str() gives.
    merged = {"signed_zero": ["0.0", "1.0"], "object_signed_zero": ["0.0", "1.0"],
              "mixed_bool_int": ["0", "1", "True"], "decimal": ["1", "2"]}
    return merged.get(name) or sorted({_cat_key(v) for v in _cells(COLUMNS[name])} - {_MISSING})


def _cells(col):
    if col.dtype == np.float32:
        return [v if float(v).is_integer() else float(str(np.float32(v))) for v in col]
    return col


def _reference_code(value: object, categories: list[str]) -> int:
    if _cat_key(value) in categories:
        return categories.index(_cat_key(value)) + 1
    if isinstance(value, Real | Decimal):  # True and False are the numbers 1 and 0
        for k, key in enumerate(categories):
            number = {"False": 0.0, "True": 1.0}.get(key)
            if (float(key) if key[-1].isdigit() else number) == value:
                return k + 1
    return 0


def _reference_codes(col: pd.Series, categories: list[str]) -> np.ndarray:
    return np.array([_reference_code(v, categories) for v in _cells(col)], dtype=np.int64)


COLUMNS = {
    "object_str": pd.Series(["b", "a", None, "c", "a", np.nan], dtype=object),
    "str": pd.Series(["b", "a", None, "c", "a", "b"], dtype="string"),
    "int": pd.Series([3, 1, 2, 10, 1, 3]),
    "int8": pd.Series([3, 1, 2, 10, 1, 3], dtype="int8"),
    "nullable_int": pd.Series([3, 1, None, 10, 1, 3], dtype="Int64"),
    "float": pd.Series([0.1, 1.0, np.nan, 1e20, 1.0, 0.1]),
    "float32": pd.Series([0.1, 1.0, np.nan, 1e20, 1.0, 0.1], dtype="float32"),
    "signed_zero": pd.Series([0.0, -0.0, 1.0, np.nan, -0.0, 0.0]),
    "inf": pd.Series([np.inf, -np.inf, 1.0, np.nan, np.inf, 0.0]),
    "bool": pd.Series([True, False, True, True, False, True]),
    "nullable_bool": pd.Series([True, False, None, True, False, True], dtype="boolean"),
    "category": pd.Series(["b", "a", None, "c", "a", "b"], dtype="category"),
    "int_category": pd.Series(pd.Categorical([3, 1, None, 10, 1, 3])),
    "datetime": pd.Series(pd.to_datetime(["2026-01-02", None, "2026-01-01"] * 2)),
    # Equal and equally hashed, but different str() keys: hashing would merge them.
    "mixed_bool_int": pd.Series([1, True, 1.0, "1", None, 0], dtype=object),
    "object_signed_zero": pd.Series([0.0, -0.0, 1.0, None, -0.0, 0.0], dtype=object),
    "decimal": pd.Series([Decimal("1.0"), Decimal("1.00"), None, Decimal("2")] , dtype=object),
    "date_objects": pd.Series([dt.date(2026, 1, 2), None, dt.date(2026, 1, 1)], dtype=object),
    "literal_missing": pd.Series([_MISSING, "a", None, "a"], dtype=object),
    "all_missing": pd.Series([None, None, None], dtype=object),
}


@pytest.mark.parametrize("name", list(COLUMNS))
def test_encoding_matches_the_per_cell_reference(name):
    col = COLUMNS[name]
    frame = pd.DataFrame({"c": col})
    pre = TabularPreprocessor("none", ["c"]).fit(frame)
    expected = _reference_categories(name)
    assert pre.categories_ == [expected]

    # Unseen values, a permuted order and a non-default index at transform time.
    other = pd.DataFrame({"c": col.iloc[::-1]})
    _, x_cat = pre.transform(other)
    np.testing.assert_array_equal(x_cat[:, 0], _reference_codes(other["c"], expected))
    assert x_cat.dtype == np.int64


@pytest.mark.parametrize("fit_name", ["int", "float", "object_str", "bool"])
@pytest.mark.parametrize("new_name", ["int", "nullable_int", "float", "str", "mixed_bool_int"])
def test_transform_dtype_may_differ_from_fit(fit_name, new_name):
    pre = TabularPreprocessor("none", ["c"]).fit(pd.DataFrame({"c": COLUMNS[fit_name]}))
    new = pd.DataFrame({"c": COLUMNS[new_name]})
    _, x_cat = pre.transform(new)
    np.testing.assert_array_equal(x_cat[:, 0], _reference_codes(new["c"], pre.categories_[0]))


@pytest.mark.parametrize("name", ["object_str", "bool", "signed_zero", "mixed_bool_int"])
def test_onehot_matches_the_per_cell_reference(name):
    col = COLUMNS[name]
    frame = pd.DataFrame({"c": col})
    pre = TabularPreprocessor("none", ["c"], cat_encoding="onehot").fit(frame)
    x_num, _ = pre.transform(frame)
    codes = _reference_codes(col, _reference_categories(name))
    n_cats = len(pre.categories_[0])
    onehot = np.eye(n_cats + 1, dtype=np.float32)[codes][:, 1:]
    if n_cats == 2:
        onehot = onehot[:, :1] - onehot[:, 1:]
    np.testing.assert_array_equal(x_num, onehot)


@pytest.mark.parametrize("encoding", ["embedding", "onehot"])
def test_work_scales_with_unique_values_not_rows(monkeypatch, encoding):
    calls = 0

    def counting(value):
        nonlocal calls
        calls += 1
        return _cat_key(value)

    monkeypatch.setattr(preprocessing, "_cat_key", counting)
    n = 5000
    frame = pd.DataFrame(
        {"s": np.resize(["a", "b", "c"], n), "i": np.arange(n) % 7, "f": (np.arange(n) % 5) / 4}
    )
    TabularPreprocessor("none", ["s", "i", "f"], cat_encoding=encoding).fit(frame).transform(frame)
    assert calls < 100


@pytest.mark.parametrize("n,m", [(1, 2), (2, 2), (7, 7), (999, 999), (5000, 1000)])
def test_column_quantiles_equal_numpy(n, m):
    rng = np.random.default_rng(n)
    x = np.column_stack([
        rng.normal(size=n), rng.integers(0, 3, n), np.zeros(n), rng.random(n) < 0.01,
        rng.lognormal(sigma=20, size=n), np.full(n, 0.3),
    ])
    want = np.quantile(x, np.linspace(0.0, 1.0, m), axis=0)
    np.testing.assert_array_equal(_column_quantiles(x, m), want)
