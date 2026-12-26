"""What a column means to the network at the edges: constant in ``fit``, unknown, or named twice."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaRegressor
from masamlp.data.preprocessing import TabularPreprocessor, as_matrix
from masamlp.data.tokenizer import FieldTokenizer


@pytest.mark.parametrize("fitted,near", [(0.1, 0.10001), (12.35, 12.352), (1.5, 1.5001)])
@pytest.mark.parametrize("dtype", [float, object, "category"])
def test_a_close_decimal_is_another_category(fitted, near, dtype):
    pre = TabularPreprocessor("none", ["c"]).fit(pd.DataFrame({"c": [fitted, 7.0]}))
    new = pd.DataFrame({"c": pd.Series([near, fitted], dtype=dtype)})
    assert pre.transform(new)[1][:, 0].tolist() == [0, pre.categories_[0].index(str(fitted)) + 1]


@pytest.mark.parametrize("scaler", ["quantile", "midrank", "rssc", "standard", "robust", "none"])
@pytest.mark.parametrize("n_categories,rare", [(2, False), (3, False), (2, True)])
def test_an_unknown_category_is_unlike_every_known_one(scaler, n_categories, rare):
    letters = np.array(list("abc"))[np.arange(600) % n_categories]
    if rare:
        letters[:594] = "a"
    frame = pd.DataFrame({"c": letters, "x": np.arange(600.0)})
    pre = TabularPreprocessor(scaler, ["c"], cat_encoding="onehot").fit(frame)
    new = pd.DataFrame({"c": [*"abc"[:n_categories], "new"], "x": 1.0})
    rows = pre.transform(new)[0][:, 1:]
    distance = np.abs(rows[:-1] - rows[-1]).max(axis=1)
    assert distance.min() > 0.4, distance
    again = TabularPreprocessor.from_state(*pre.get_state())
    np.testing.assert_array_equal(again.transform(new)[0], pre.transform(new)[0])


def test_a_model_from_before_keeps_the_ranks_of_its_onehot_columns():
    frame = pd.DataFrame({"c": ["a", "b"] * 300, "x": np.arange(600.0)})
    pre = TabularPreprocessor("quantile", ["c"], cat_encoding="onehot").fit(frame)
    meta, arrays = pre.get_state()
    del meta["onehot_ranked"]
    old = TabularPreprocessor.from_state(meta, arrays).transform(frame[:2])[0][:, 1]
    np.testing.assert_allclose(old, [5.1993, -0.0021], atol=1e-3)


@pytest.mark.parametrize("scaler", ["quantile", "midrank", "rssc", "standard", "robust"])
def test_a_column_without_a_spread_in_fit_says_nothing_later(scaler):
    frame = pd.DataFrame({"x": np.arange(100.0), "empty": np.nan, "one": 1.0})
    pre = TabularPreprocessor(scaler).fit(frame)
    pre = TabularPreprocessor.from_state(*pre.get_state())
    out = pre.transform(pd.DataFrame({"x": [1.0, 2.0], "empty": [1e6, 0], "one": [1.0, 1e6]}))[0]
    assert (out[:, 1:] == 0).all()


def test_robust_scales_a_column_whose_quartiles_are_equal():
    column = np.r_[np.zeros(80), np.linspace(49_000, 51_000, 20)]
    pre = TabularPreprocessor("robust").fit(pd.DataFrame({"x": column}))
    assert np.abs(pre.transform(pd.DataFrame({"x": column}))[0]).max() <= 2


def test_rows_as_lists_keep_their_booleans():
    frame = pd.DataFrame({"f": [True, False] * 20, "x": np.arange(40.0)})
    for train in (frame, frame.astype(object).to_numpy().tolist()):
        pre = TabularPreprocessor("none").fit(train)
        assert pre.transform([[True, 1.5], [False, 2.0]])[1][:, 0].tolist() == [2, 1]


def test_a_name_that_two_columns_have_cannot_choose_one(reg_data):
    X, y, *_ = reg_data
    frame = pd.DataFrame(np.asarray(X)[:, :3], columns=["a", "a", "b"])
    base = dict(device="cpu", n_epochs=1)
    MasaRegressor(**base).fit(frame, y)
    for named in ({"categorical_features": ["a"]}, {"num_embedding_cols": ["a", "b"]}):
        with pytest.raises(ValueError, match="'a' is the name of 2 columns"):
            MasaRegressor(**base, num_embedding="plr", **named).fit(frame, y)


def test_text_in_a_column_of_numbers_names_the_column():
    pre = TabularPreprocessor().fit(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
    new = pd.DataFrame({"a": [1.0, 2.0], "b": pd.Series(["5", "n/a"], dtype=object)})
    with pytest.raises(ValueError, match="column 'b'.*'n/a'"):
        pre.transform(new)


def test_rows_that_are_arrays_keep_their_type():
    rows = [row for row in np.random.default_rng(0).random((5, 2)).astype("float32")]
    assert as_matrix(rows).dtype == np.float32
    assert as_matrix([torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]).dtype == np.float32
    assert as_matrix([np.array(["a", "1"]), np.array(["b", "2"])]).dtype == object
    assert as_matrix([np.array([1, 2]), [True, 1.5]]).tolist() == [[1, 2], [True, 1.5]]


def test_lists_and_arrays_of_the_same_rows_agree():
    rows = [[True, 1.5], [False, 2.5], [True, 0.5]]
    for fitted, new in ((rows, np.array(rows)), (np.array(rows), rows)):
        pre = TabularPreprocessor("none", [0]).fit(fitted)
        np.testing.assert_array_equal(pre.transform(new)[1], pre.transform(fitted)[1])
        assert (pre.transform(new)[1] > 0).all()


def test_text_in_a_column_of_numbers_is_named_by_the_tokenizer_too():
    tokens = FieldTokenizer([]).fit(pd.DataFrame({"x": np.arange(50.0)}))
    with pytest.raises(ValueError, match="'x'.*'many'"):
        tokens.transform(pd.DataFrame({"x": [1.0, "many"]}))
