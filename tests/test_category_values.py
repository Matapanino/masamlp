"""A category is its value: the dtype a column happens to have does not matter."""

from __future__ import annotations

import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from masamlp import MasaClassifier
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.data.tokenizer import FieldTokenizer

DTYPES = ["int64", "int8", "uint64", "Int64", "float64", "float32", "float16", "Float64", "object",
          "category"]


def codes(train, new, **settings):
    pre = TabularPreprocessor("none", ["c"], **settings).fit(pd.DataFrame({"c": train}))
    return pre.transform(pd.DataFrame({"c": new}))[1][:, 0].tolist()


@pytest.mark.parametrize("new", DTYPES)
@pytest.mark.parametrize("fitted", DTYPES)
def test_equal_numbers_of_any_dtype_are_one_category(fitted, new):
    column = pd.Series([10, 2, 0, 1, 2])
    assert codes(column.astype(fitted), column.astype(new)) == [3, 4, 1, 2, 4]
    onehot = TabularPreprocessor("none", ["c"], cat_encoding="onehot")
    onehot.fit(pd.DataFrame({"c": column.astype(fitted)}))
    np.testing.assert_array_equal(
        onehot.transform(pd.DataFrame({"c": column.astype(new)}))[0],
        onehot.transform(pd.DataFrame({"c": column.astype(fitted)}))[0],
    )


def test_one_missing_cell_leaves_the_other_cells_alone():
    # pandas turns the integers into floats to make room for it.
    assert codes([1, 2, 1, 2], [1, 2, None]) == [1, 2, 0]
    assert codes([1, None, 2], [1, 2, 3]) == [1, 2, 0]
    separate = pd.Series([2, None, 1]).astype("category")
    assert codes(pd.Series([1, 2]).astype("category"), separate) == [2, 0, 1]


def test_equal_numbers_in_one_column_are_one_category():
    mixed = pd.Series([1, 1.0, np.int8(1), "a", 2.0, None, np.float32(2)], dtype=object)
    assert codes(mixed, mixed) == [1, 1, 1, 3, 2, 0, 2]
    assert codes(mixed, mixed[::-1]) == [2, 0, 2, 3, 1, 1, 1]
    zeros = pd.Series([0.0, -0.0, 1.0, -0.0])
    assert codes(zeros, zeros) == [1, 1, 2, 1]
    assert codes(zeros, [0, 1, 0]) == [1, 2, 1]
    assert codes([0, 1], zeros) == [1, 1, 2, 1]


def test_the_same_fraction_in_single_and_double_precision():
    single = pd.Series([0.1, 0.25, 7.3], dtype="float32")
    assert codes(single, single.astype("float64")) == [1, 2, 3]
    assert codes(single.astype("float64"), single) == [1, 2, 3]


def test_a_close_number_is_another_category():
    assert codes([2**60 + 1, 5], [2.0**60, 5.0]) == [0, 2]
    assert codes([10**30, 5], pd.Series([10**30, 10**400, 5], dtype=object)) == [1, 0, 2]
    assert codes([1.0, 1e300], [np.inf, 1e300, -np.inf, 1.0]) == [0, 2, 0, 1]


def test_strings_stay_strings():
    text = pd.Series(["1", "1.0", "01"])
    assert codes(text, text) == [2, 3, 1]
    assert codes([1, 2], ["1", "1.0", "2"]) == [1, 0, 2]  # "1" is what it always was to 1
    assert codes([1.0, 2.0], ["1", "1.0", "2"]) == [0, 1, 0]
    assert codes(text, [1, 5]) == [2, 0]
    assert codes(text, [1.0, 5.0]) == [3, 0]
    assert codes(["1", "2"], [2.0, np.nan]) == [2, 0]  # 2.0 is 2
    flags = pd.Series([True, False, True])
    assert codes(flags, [1, 0, 1]) == [0, 0, 0]  # True is no number
    prices = [Decimal("1.0"), Decimal("2")]
    assert codes(prices, [Decimal("1.0"), Decimal("1")]) == [1, 0]


@pytest.mark.parametrize("stored,new,expected", [
    (["1.0", "2.0"], [1.0, 2.0, None], [1, 2, 0]),  # fitted on floats, then on integers
    (["1.0", "2.0"], [1, 2, 3], [1, 2, 0]),
    (["1", "2"], [1.0, 2.0, None], [1, 2, 0]),
    (["1.0", "2.0"], ["1.0", "2.0", "1"], [1, 2, 0]),  # or on strings
    # Categories that this version would not have kept apart.
    (["-0.0", "0.0", "1.0"], [0.0, -0.0, 1.0], [2, 1, 3]),
    (["1", "1.0", "a"], pd.Series([1, 1.0, "a"], dtype=object), [1, 2, 3]),
])
def test_categories_saved_by_version_0_16(stored, new, expected):
    meta, arrays = TabularPreprocessor("none", ["c"]).fit(pd.DataFrame({"c": ["x"]})).get_state()
    pre = TabularPreprocessor.from_state({**meta, "categories": [stored]}, arrays)
    assert pre.transform(pd.DataFrame({"c": new}))[1][:, 0].tolist() == expected


def test_the_tokenizer_reads_values_too():
    frame = pd.DataFrame({"c": np.arange(600) % 300, "x": np.arange(600.0)})  # two slots
    tokens = FieldTokenizer(["c"]).fit(frame)
    want = tokens.transform(frame)[1]
    gap = frame.assign(c=frame["c"].where(frame.index > 0))
    got = tokens.transform(gap)[1]
    np.testing.assert_array_equal(got[1:], want[1:])
    assert (got[0, :2] == 0).all()
    mixed = pd.DataFrame({"c": pd.Series([1, 1.0, "a", -0.0, 0], dtype=object)})
    tokens = FieldTokenizer(["c"]).fit(mixed)
    assert tokens.transform(mixed)[1][:, 0].tolist() == [2, 2, 3, 1, 1]


def test_predictions_survive_a_missing_cell(tmp_path):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"c": rng.integers(0, 4, 300), "x": rng.normal(size=300)})
    y = (X["c"] % 2).to_numpy()
    model = MasaClassifier(model="grn", model_params={"d": 8, "n_blocks": 1}, n_epochs=3,
                           device="cpu", categorical_features=["c"], random_state=0).fit(X, y)
    model.save_model(str(tmp_path / "m"))
    gap = X.assign(c=X["c"].where(X.index > 0))
    for fitted in (model, MasaClassifier.load_model(str(tmp_path / "m"))):
        np.testing.assert_array_equal(fitted.predict_proba(gap)[1:], model.predict_proba(X)[1:])


@pytest.mark.parametrize("new", ["float32", "Float32", "float16", "float64"])
@pytest.mark.parametrize("fitted", ["float32", "Float32", "float16"])
def test_equal_fractions_of_any_dtype_are_one_category(fitted, new):
    column = pd.Series([0.1, 0.25, 7.3], dtype=fitted)  # what 0.1 is in this dtype
    if np.dtype(new.lower()) < np.dtype(fitted.lower()):
        pytest.skip("cannot hold the values")
    assert codes(column, column.astype(new)) == [1, 2, 3]


def test_a_list_of_rows_keeps_its_numbers():
    """NumPy would turn all of its cells into text."""
    pre = TabularPreprocessor("none").fit([[1.5, "a"], [2.5, "b"], [3.5, "a"]])
    x_num, x_cat = pre.transform([[2.0, "b"]])
    assert x_num.tolist() == [[2.0]] and x_cat.tolist() == [[2]]


@pytest.mark.parametrize("pre", [
    lambda: TabularPreprocessor(categorical_features=["c"]),
    lambda: TabularPreprocessor(categorical_features=["c"], cat_encoding="onehot"),
    lambda: FieldTokenizer(["c"]),
], ids=["embedding", "onehot", "tokens"])
def test_a_column_of_unknown_categories_only_is_named(pre):
    frame = pd.DataFrame({"c": [True, False, True] * 10, "x": np.arange(30.0)})
    fitted = pre().fit(frame)
    with pytest.warns(UserWarning, match=r"no row of column 'c' has a category that `fit` saw.*'1"):
        fitted.transform(frame.assign(c=frame["c"].astype(int)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted.transform(frame)
        fitted.transform(frame.assign(c=np.nan))  # missing is not unknown
        fitted.transform(frame.assign(c=[1] * 29 + [True]).astype({"c": object}))
        fitted.transform(frame.assign(c=1)[:19])  # may be chance
