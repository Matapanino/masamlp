"""Rare levels share a code with future values, but never with missing cells."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from conftest import TINY_PARAMS
from masamlp import MasaClassifier, MasaRegressor, MasaSurvival
from masamlp.data.preprocessing import TabularPreprocessor


@pytest.mark.parametrize("missing, last", [("unknown", 0), ("category", 3)])
def test_bounds_and_missing(missing, last):
    frame = pd.DataFrame({"wide": ["a", "a", "b", "b", "b", "c", None],
                          "small": ["a", "b", "b", "b", "b", "b", None]})
    pre = TabularPreprocessor("none", onehot_max_categories=2, cat_min_count=3,
                              cat_missing=missing).fit(frame)
    new = pd.DataFrame({k: ["a", "b", "c", "new", None] for k in frame})
    np.testing.assert_array_equal(pre.transform(new)[1],
                                  [[2, 1], [1, 2], [2, 0], [2, 0], [last, last]])


@pytest.mark.parametrize("minimum, expected", [(2, [1, 2, 3, 0, 0]), (3, [1, 1, 1, 1, 0])])
def test_numeric_array_all_or_none(minimum, expected):
    pre = TabularPreprocessor("none", [0], onehot_max_categories=2, cat_min_count=minimum,
                              cat_missing="category").fit(np.array([[1], [2], [3]] * 2))
    new = np.array([[1], [2], [3], [4], [np.nan]])
    np.testing.assert_array_equal(pre.transform(new)[1][:, 0], expected)


def test_hybrid_after_merging():
    pre = TabularPreprocessor("none", cat_encoding="hybrid", onehot_max_categories=2,
                              cat_min_count=2).fit(pd.DataFrame({"c": list("abbc")}))
    num, cat = pre.transform(pd.DataFrame({"c": ["a", "b", "c", "new", None]}))
    assert cat.shape == (5, 0)
    np.testing.assert_array_equal(num[:, 0], [-1, 1, -1, -1, 0])


@pytest.mark.parametrize("bad", [0, -1, 2.0, True, "2"])
def test_invalid(bad):
    with pytest.raises(ValueError, match="cat_min_count"):
        MasaClassifier(cat_min_count=bad, device="cpu").fit([[1], [2]], [0, 1])


@pytest.mark.parametrize("model, params, advice", [
    ("gnn", {}, "id_min_count"), ("gpt", {}, "None"), ("gpt", {"label_position": "any"}, "None"),
])
def test_incompatible(model, params, advice):
    with pytest.raises(ValueError, match=f"cat_min_count.*{advice}"):
        MasaClassifier(model=model, model_params=params, cat_min_count=2,
                       device="cpu").fit([[1], [2]], [0, 1])


@pytest.mark.parametrize("cls", [MasaRegressor, MasaClassifier, MasaSurvival])
def test_clone(cls):
    assert cls().get_params()["cat_min_count"] is None
    assert clone(cls(cat_min_count=3)).get_params()["cat_min_count"] == 3


def test_old_state():
    pre = TabularPreprocessor().fit(pd.DataFrame({"k": list("abc")}))
    meta, arrays = pre.get_state()
    del meta["cat_min_count"], meta["rare_keys"], meta["unseen_rare"]
    old = TabularPreprocessor.from_state(meta, arrays)
    assert old.cat_min_count is None
    np.testing.assert_array_equal(old.transform(pd.DataFrame({"k": ["new"]}))[1], [[0]])


@pytest.mark.parametrize("encoding", ["embedding", "hybrid"])
def test_manual_merge_save_and_continue(tmp_path, encoding):
    X = pd.DataFrame({"k": list("ab" * 30 + "cd"), "x": np.arange(62)})
    y = np.sin(X.x.to_numpy())
    weight = np.ones(len(y))
    weight[-1] = 10
    new = pd.DataFrame({"k": ["d", "a", "c", "new", None], "x": np.arange(5)})
    settings = dict(device="cpu", n_epochs=2, random_state=0, model_params=TINY_PARAMS["resnet"],
                    onehot_max_categories=3, cat_encoding=encoding, numeric_scaler="none")
    plain = MasaRegressor(**settings).fit(X, y, sample_weight=weight)
    manual = MasaRegressor(**settings).fit(X.replace(["c", "d"], "rare"), y, sample_weight=weight)
    est = MasaRegressor(**settings, cat_min_count=2).fit(X, y, sample_weight=weight)
    want = manual.predict(new.replace(["c", "d", "new"], "rare"))
    np.testing.assert_array_equal(est.predict(new), want)
    est.save_model(str(tmp_path / "model"))
    loaded = MasaRegressor.load_model(str(tmp_path / "model"))
    np.testing.assert_array_equal(loaded.predict(new), want)
    for start, other in [(loaded, plain), (plain, loaded)]:
        later = clone(start).set_params(n_epochs=0).fit(X, y, init_model=start)
        assert later.preprocessor_ is start.preprocessor_
        with pytest.raises(ValueError, match="cat_min_count"):
            clone(other).fit(X, y, init_model=start)


def test_rare_key_precedes_numeric_fallback():
    # Both 1 and True were fitted, so they have distinct keys even after merging.
    frame = pd.DataFrame({"k": [True, True, 1, 0, "a", "a"]})
    pre = TabularPreprocessor("none", cat_min_count=2, onehot_max_categories=2).fit(frame)
    np.testing.assert_array_equal(pre.transform(frame)[1][:, 0], [1, 1, 3, 3, 2, 2])


def test_invalid_even_when_equal_to_init_setting():
    X = pd.DataFrame({"k": list("aabbcc")})
    est = MasaRegressor(device="cpu", n_epochs=1, cat_min_count=2).fit(X, np.arange(6))
    with pytest.raises(ValueError, match="cat_min_count"):
        clone(est).set_params(cat_min_count=2.0).fit(X, np.arange(6), init_model=est)


def test_a_column_in_another_spelling_still_warns():
    """All its rows get the merged code, which tells as little as unknown does."""
    frame = pd.DataFrame({"k": [f"v{i % 30}" for i in range(300)] + ["r1"] * 3 + ["r2"] * 2})
    pre = TabularPreprocessor("none", cat_min_count=5).fit(frame)
    assert pre.unseen_rare_ == [0]
    with pytest.warns(UserWarning, match="no row of column 'k' has a category"):
        pre.transform(pd.DataFrame({"k": [f"V{i}" for i in range(30)]}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pre.transform(pd.DataFrame({"k": ["r2"] + [f"V{i}" for i in range(30)]}))


@pytest.mark.parametrize("rows, code", [(4, 0), (5, 3)])
@pytest.mark.parametrize("encoding", ["embedding", "onehot"])
def test_unseen_values_do_not_rest_on_a_few_rows(rows, code, encoding):
    """One outlying row would otherwise decide the predictions of all values to come."""
    frame = pd.DataFrame({"k": list("a" * 9 + "b" * 9) + [f"r{i}" for i in range(rows)]})
    pre = TabularPreprocessor("none", cat_encoding=encoding, onehot_max_categories=2,
                              cat_min_count=5).fit(frame)
    meta, arrays = pre.get_state()
    for p in (pre, TabularPreprocessor.from_state(json.loads(json.dumps(meta)), arrays)):
        num, cat = p.transform(pd.DataFrame({"k": ["a", "b", "r0", "new", None]}))
        got = cat[:, 0] if encoding == "embedding" else num @ [1, 2, 3]
        np.testing.assert_array_equal(got, [1, 2, 3, code, 0])


def test_a_column_that_becomes_one_level_warns():
    frame = pd.DataFrame({"k": list("abcdefghijkl") * 5, "x": np.arange(60)})
    with pytest.warns(UserWarning, match="every value of column 'k'.*cat_min_count=6"):
        TabularPreprocessor("none", cat_min_count=6).fit(frame)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TabularPreprocessor("none", cat_min_count=5).fit(frame)
