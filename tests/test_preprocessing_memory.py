"""The preprocessor works on some rows at a time and holds no second copy of a table."""

import tracemalloc

import numpy as np
import pandas as pd
import pytest

import masamlp.data.preprocessing as preprocessing
from masamlp.data.preprocessing import TabularPreprocessor

RNG = np.random.default_rng(0)


@pytest.mark.parametrize("scaler", ["quantile", "midrank", "standard", "robust", "rssc", "none"])
def test_blocks_of_rows_change_nothing(scaler, monkeypatch):
    n = 500
    df = pd.DataFrame({
        "a": RNG.exponential(size=n), "b": np.where(RNG.random(n) < 0.1, np.nan, 1.0),
        "few": RNG.choice(["x", "y", None], n), "day": pd.date_range("2024-01-01", periods=n),
        "mixed": [(1, "1.5", 2.5)[i % 3] for i in range(n)],
    })  # fmt: skip
    kept = df.copy()
    p = TabularPreprocessor(numeric_scaler=scaler, cat_encoding="hybrid", common_scale_cols=["a"],
                            onehot_max_categories=2, numeric_missing="indicator")
    want = p.fit_transform(df)
    assert want[0].shape == (n, 5) and want[1].shape == (n, 1)
    pd.testing.assert_frame_equal(df, kept)
    for size in (1, 99, 250):
        monkeypatch.setattr(preprocessing, "_ROWS_AT_ONCE", size)
        for got, whole in zip(p.transform(df), want, strict=True):
            np.testing.assert_array_equal(got, whole)
            assert got.dtype == whole.dtype
    assert [part.shape for part in p.transform(df[:0])] == [(0, 5), (0, 1)]


@pytest.mark.parametrize("scaler", ["quantile", "rssc"])
def test_no_step_holds_the_table_twice(scaler, monkeypatch):
    monkeypatch.setattr(preprocessing, "_ROWS_AT_ONCE", 5_000)
    X = RNG.normal(size=(50_000, 20))  # 8 MB
    p = TabularPreprocessor(numeric_scaler=scaler)
    tracemalloc.start()
    p.fit(X)
    fit = tracemalloc.get_traced_memory()[1]
    tracemalloc.reset_peak()
    p.transform(X)
    transform = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert fit < 1.5 * X.nbytes  # one float64 copy and masks
    assert transform < 1.0 * X.nbytes  # the float32 result and one block
