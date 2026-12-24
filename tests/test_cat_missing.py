"""``cat_missing="category"``: a missing category is not read like a new one."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import TINY_PARAMS, TRAIN_KWARGS
from masamlp import MasaClassifier, MasaRegressor
from masamlp.data.preprocessing import TabularPreprocessor

FRAME = pd.DataFrame({"k": ["b", None, "a", "b", None], "whole": list("xyxyx")})
NEW = pd.DataFrame({"k": ["new", np.nan, "a"], "whole": ["x", None, "new"]})


def test_embedding_codes():
    plain = TabularPreprocessor("none").fit(FRAME)
    pre = TabularPreprocessor("none", cat_missing="category").fit(FRAME)
    assert plain.cat_cardinalities_ == [3, 3] and pre.cat_cardinalities_ == [4, 3]
    assert plain.transform(FRAME)[1][:, 0].tolist() == [2, 0, 1, 2, 0]
    assert pre.transform(FRAME)[1][:, 0].tolist() == [2, 3, 1, 2, 3]  # the others keep theirs
    assert plain.transform(NEW)[1].tolist() == [[0, 1], [0, 0], [1, 0]]
    # Never missing in fit: nothing is known about it.
    assert pre.transform(NEW)[1].tolist() == [[0, 1], [3, 0], [1, 0]]


def test_onehot_columns():
    pre = TabularPreprocessor("none", cat_encoding="onehot", cat_missing="category").fit(FRAME)
    assert pre.transform_width() == (4, 0) and pre.numeric_chunk_sizes() == [3, 1]
    assert pre.numeric_sources() == ["k", "k", "k", "whole"]
    assert pre.transform(NEW)[0].tolist() == [[0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0]]


def test_hybrid_counts_missing_as_one_category():
    for limit, widths in ((3, (4, 0)), (2, (1, 1))):
        pre = TabularPreprocessor("none", cat_encoding="hybrid", onehot_max_categories=limit,
                                  cat_missing="category").fit(FRAME)
        assert pre.transform_width() == widths


@pytest.mark.parametrize("column", [
    pd.Series([1, None, 2], dtype="Int64"), pd.Series([1.0, np.nan, 2.0]),
    pd.Series([True, None, False], dtype="boolean"), pd.Series(["a", None, "b"], dtype="category"),
    pd.Series([1, None, "a"], dtype=object), pd.Series([-0.0, np.nan, 1.0]),
])
def test_every_kind_of_missing(column):
    frame = pd.DataFrame({"c": column})
    pre = TabularPreprocessor("none", ["c"], cat_missing="category").fit(frame)
    assert sorted(pre.transform(frame)[1][:, 0]) == [1, 2, 3]
    assert pre.transform(frame)[1][1, 0] == 3
    for value in (None, np.nan, pd.NA, pd.NaT):
        new = pd.DataFrame({"c": pd.Series([value], dtype=object)})
        assert pre.transform(new)[1].tolist() == [[3]]


def test_a_column_that_is_always_missing():
    frame = pd.DataFrame({"c": pd.Series([None, None], dtype=object)})
    pre = TabularPreprocessor("none", cat_missing="category").fit(frame)
    assert pre.cat_cardinalities_ == [2] and pre.transform(frame)[1].tolist() == [[1], [1]]


@pytest.mark.parametrize("encoding", ["embedding", "onehot", "hybrid"])
def test_state(encoding):
    pre = TabularPreprocessor(cat_encoding=encoding, cat_missing="category").fit(FRAME)
    again = TabularPreprocessor.from_state(*pre.get_state())
    assert again.cat_missing == "category"
    for frame in (FRAME, NEW):
        for a, b in zip(pre.transform(frame), again.transform(frame), strict=True):
            np.testing.assert_array_equal(a, b)
    meta, arrays = TabularPreprocessor(cat_encoding=encoding).fit(FRAME).get_state()
    del meta["cat_missing"]  # saved by 0.16
    assert TabularPreprocessor.from_state(meta, arrays).cat_missing == "unknown"


def test_other_values_are_rejected():
    with pytest.raises(ValueError, match="cat_missing"):
        MasaClassifier(cat_missing="drop", device="cpu").fit(FRAME, [0, 1, 0, 1, 1])


@pytest.mark.parametrize("encoding", ["embedding", "onehot", "hybrid"])
@pytest.mark.parametrize("model", ["realmlp", "ft_transformer", "tabm"])
def test_a_new_category_is_not_read_as_missing(tmp_path, model, encoding):
    rng = np.random.default_rng(0)
    k = rng.choice(["a", "b", "c", None], 400, p=[0.25, 0.25, 0.2, 0.3])
    X = pd.DataFrame({"k": pd.Series(k, dtype=object), "x": rng.normal(size=400)})
    y = np.where(X["k"].isna(), 1.0, 0.0)
    new = pd.DataFrame({"k": ["new", None, "a"], "x": [0.0, 0.0, 0.0]})
    settings = {**TRAIN_KWARGS.get(model, {"learning_rate": 3e-3}), "model": model, "n_epochs": 40,
                "model_params": TINY_PARAMS[model], "device": "cpu", "random_state": 0,
                "cat_encoding": encoding, "numeric_scaler": "standard"}
    default = MasaRegressor(**settings).fit(X, y).predict(new)
    assert default[0] == default[1] > 0.6
    est = MasaRegressor(**settings, cat_missing="category").fit(X, y)
    got = est.predict(new)
    assert got[1] > 0.6 and got[2] < 0.3 and got[1] - got[0] > 0.2
    est.save_model(str(tmp_path / "m"))
    loaded = MasaRegressor.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict(new), got)
    later = MasaRegressor(**{**settings, "n_epochs": 0}, cat_missing="category")
    np.testing.assert_allclose(later.fit(X, y, init_model=loaded).predict(new), got, atol=1e-5)
    with pytest.raises(ValueError, match="cat_missing"):
        MasaRegressor(**settings).fit(X, y, init_model=est)
