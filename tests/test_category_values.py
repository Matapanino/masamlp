"""A category is its value: the dtype a column happens to have does not matter."""

from __future__ import annotations

import warnings
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from masamlp import MasaClassifier
from masamlp.data.preprocessing import TabularPreprocessor, _find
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


@pytest.mark.parametrize("large", [2**53 + 1, -2**53 - 1, 2**63 + 1])
@pytest.mark.parametrize("kind", [TabularPreprocessor, FieldTokenizer])
def test_large_ids_with_a_missing_cell(large, kind):
    other = int(float(large))
    rows = np.array([[other, 1], [large, 2], [None, None]], dtype=object)
    pre = kind(categorical_features=[0]).fit(rows[:2])
    want = pre.transform(rows[:2])[1]
    assert want[0, 0] != want[1, 0]
    np.testing.assert_array_equal(pre.transform(rows)[1][:2], want)
    fitted = kind(categorical_features=[0]).fit(rows)
    np.testing.assert_array_equal(fitted.transform(rows)[1][:2], want)
    assert fitted._as_frame(rows).iloc[:, 1].dtype == np.float64


@pytest.mark.parametrize("cells", [[2**63 + 1, -5], [10**30, 5], [-(2**63), 5], [2**53 + 1, True]])
def test_large_ids_of_any_size(cells):
    rows = np.array([[c] for c in [*cells, None]], dtype=object)
    pre = TabularPreprocessor(categorical_features=[0]).fit(rows)
    assert sorted(pre.transform(rows)[1][:, 0].tolist()) == [0, 1, 2]


def test_large_ids_with_a_fraction_keep_the_column_numeric_unless_listed():
    rows = np.array([[2**53], [2**53 + 1], [1.5], [None]], dtype=object)
    assert TabularPreprocessor().fit(rows).numeric_idx_ == [0]
    pre = TabularPreprocessor(categorical_features=[0]).fit(rows)
    assert pre.transform(rows)[1][:, 0].tolist() == [2, 3, 1, 0]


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


@pytest.mark.parametrize("kind", [TabularPreprocessor, FieldTokenizer])
@pytest.mark.parametrize("dtype", ["Float32", "float32", "float64"])
def test_fractions_across_the_float_types(kind, dtype):
    # 1234.015625 is exact in single precision, whose text is 1234.0156.
    values = pd.Series([1234.015625, 7, 0.5] * 2)
    fitted = kind(categorical_features=["c"]).fit(pd.DataFrame({"c": values.astype(dtype)}))
    pre = kind.from_state(*fitted.get_state())
    for new in ("Float32", "float32", "float64"):
        got = pre.transform(pd.DataFrame({"c": values.astype(new)}))[1]
        assert got[:, 0].tolist() == [2, 3, 1] * 2


@pytest.mark.parametrize("single", ["float32", "Float32"])
def test_a_double_column_can_arrive_in_single_precision(single):
    column = pd.Series([0.1, 0.2, 3.7])
    assert codes(column, column.astype(single)) == [1, 2, 3]


def test_a_close_number_is_another_category():
    assert codes([2**60 + 1, 5], [2.0**60, 5.0]) == [0, 2]
    assert codes([10**30, 5], pd.Series([10**30, 10**400, 5], dtype=object)) == [1, 0, 2]
    assert codes([1.0, 1e300], [np.inf, 1e300, -np.inf, 1.0]) == [0, 2, 0, 1]


@pytest.mark.parametrize("known,new", [
    (200.1, 200.125), (300.2, 300.25), (1234567.1, 1234567.125), (123456.16, 123456.15625),
])
def test_a_fraction_uses_its_short_spelling_only_as_a_fallback(known, new):
    assert codes([known, 5.5], [new]) == codes([known, 5.5], [known])
    assert codes([known, new], [new]) != codes([known, new], [known])
    pre = TabularPreprocessor("none", [0]).fit(pd.DataFrame({"c": [known, 5.5]}))
    meta, arrays = pre.get_state()
    meta.pop("same_values")
    old = TabularPreprocessor.from_state(meta, arrays)
    assert old.transform(pd.DataFrame({"c": [new]}))[1].tolist() == [[0]]


def test_a_large_number_is_not_read_by_its_rounded_text():
    # Some versions of NumPy write the float32 123456792 as 123456790.0.
    known, new = [123456790.0, 5.0], [123456792, 123456790]
    for dtype in ("int64", "float32", "Float32"):
        assert codes(known, pd.Series(new[:1], dtype=dtype)) == [0]
    assert codes(pd.Series([123456792, 5], dtype="Float32"), new) == [1, 0]
    assert codes([10010.0, 1.0], pd.Series([10008, 1], dtype="float16")) == [0, 1]


def test_large_whole_numbers_of_models_of_version_0_16():
    # From a nullable Float32 they kept the text of NumPy, "1.234567e+06" since NumPy 2.
    known = {str(np.float32(1234567)): 1, str(np.float32(1e10)): 3}
    for kind in (int, float, np.float32):
        assert [_find(known, kind(v), 0) for v in (1234567, 1234568, 10**10)] == [1, 0, 3]
    assert _find({"1e+16": 1}, np.float32(1e16), 0) == 0  # a float64: the float32 is another number


def test_one_and_zero_are_true_and_false_where_these_were_fitted():
    flags = pd.Series([True, False, True])
    for new in ([1, 0, 1], [1.0, 0.0, 1.0], [1.0, -0.0, None], [2, 0.5, "1"]):
        want = {1: 2, 0: 1}
        expected = [0 if isinstance(v, str) else want.get(v, 0) for v in new]
        assert codes(flags, pd.Series(new, dtype=object)) == expected
    assert codes([1, 0, 2], flags) == [2, 1, 2]
    assert codes([1.0, 0.0, None], pd.Series([True, False, None], dtype=object)) == [2, 1, 0]
    # A column that holds both keeps them apart.
    both = pd.Series([True, 1, False, 0], dtype=object)
    assert len(set(codes(both, both))) == 4


def test_strings_stay_strings():
    text = pd.Series(["1", "1.0", "01"])
    assert codes(text, text) == [2, 3, 1]
    assert codes([1, 2], ["1", "1.0", "2"]) == [1, 0, 2]  # "1" is what it always was to 1
    assert codes([1.0, 2.0], ["1", "1.0", "2"]) == [0, 1, 0]
    assert codes(text, [1, 5]) == [2, 0]
    assert codes(text, [1.0, 5.0]) == [3, 0]
    assert codes(["1", "2"], [2.0, np.nan]) == [2, 0]  # 2.0 is 2
    prices = [Decimal("1.0"), Decimal("2")]
    assert codes(prices, [Decimal("1.0"), Decimal("1")]) == [1, 1]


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
    frame = pd.DataFrame({"c": ["yes", "no", "yes"] * 10, "x": np.arange(30.0)})
    fitted = pre().fit(frame)
    with pytest.warns(UserWarning, match=r"no row of column 'c' has a category that `fit` saw.*'Y"):
        fitted.transform(frame.assign(c=frame["c"].str.upper()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted.transform(frame)
        fitted.transform(frame.assign(c=np.nan))  # missing is not unknown
        fitted.transform(frame.assign(c=["YES"] * 29 + ["no"]))
        fitted.transform(frame.assign(c="YES")[:19])  # may be chance
