"""What a column means to the network at the edges: constant in ``fit``, unknown, or named twice."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaRegressor
from masamlp.data.preprocessing import TabularPreprocessor, as_matrix
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.utils.validation import as_table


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


KINDS = [TabularPreprocessor, FieldTokenizer]


class Table:
    def __init__(self, frame):
        self.frame = frame

    def to_pandas(self):
        return self.frame

    def __array__(self, dtype=None, copy=None):
        return np.zeros(self.frame.shape, dtype=dtype)  # the lossy array conversion


def same(pre, a, b):
    for left, right in zip(pre.transform(a), pre.transform(b), strict=True):
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("kind", KINDS)
def test_array_fit_reads_the_columns_of_other_tables_by_position(kind):
    x = np.arange(12.).reshape(6, 2)
    frame = pd.DataFrame({"b": x[:, 0], "a": pd.to_timedelta(x[:, 1], unit="s")})
    same(kind().fit(x), Table(frame), x)


@pytest.mark.parametrize("kind", KINDS)
def test_state_before_same_values(kind):
    x = np.array([[.1, 1234567., 0], [.9, 1234567.125, 1], [.9, 1234567.25, 2]])
    meta, arrays = kind().fit(x).get_state()
    meta.pop("same_values", None)
    old = kind.from_state(meta, arrays)
    dates = pd.DataFrame(x)
    dates[2] = pd.date_range("1970", periods=3, freq="s")
    same(old, dates, x)
    same(old, Table(dates), np.zeros_like(x))
    if kind is FieldTokenizer:
        assert old.transform(x)[1].tolist() == [[1, 1, 1], [2, 2, 2], [2, 3, 3]]
        assert old.transform(x.astype("f"))[1].tolist() == [[1, 1, 1], [2, 1, 2], [2, 1, 3]]
    else:
        end = np.float32(5.1993375)
        expected = np.array([[-end] * 3, [end, 0, 0], [end] * 3], dtype="f")
        np.testing.assert_array_equal(old.transform(x)[0], expected)
        expected[1:, 0] = -3.7351672e-8
        np.testing.assert_array_equal(old.transform(x.astype("f"))[0], expected)


def test_double_integer_and_text_keep_their_inputs():
    x = pd.DataFrame({"a": [.1, .9, .9], "b": [0, 1, 2], "c": ["z", "q", "q"]})
    numbers, codes = TabularPreprocessor().fit_transform(x)
    end = np.float32(5.1993375)
    np.testing.assert_array_equal(numbers, [[-end, -end], [end, 0], [end, end]])
    assert codes.tolist() == [[2], [1], [1]]
    assert FieldTokenizer().fit_transform(x)[1].tolist() == [[1, 1, 2], [2, 2, 1], [2, 3, 1]]


@pytest.mark.parametrize("dtype", [
    "float16", "float32", "Float32", "Sparse[float32]", "float[pyarrow]",
])
def test_short_decimals_before_scaling(dtype):
    if "arrow" in dtype:
        pytest.importorskip("pyarrow")
    x = pd.DataFrame({"price": [.1, .9, .9, np.nan]})
    narrow = x.astype(dtype)
    for train in (x, narrow):
        same(TabularPreprocessor().fit(train), x, narrow)


def test_every_half_precision_value_and_neighbouring_measurements():
    half = np.arange(65536, dtype="uint16").view("float16")
    steps = np.float32(1e6 + np.arange(100) / 16)
    for x in (half[np.isfinite(half)], steps):
        frame = pd.DataFrame({"x": x})
        values = TabularPreprocessor().fit(frame)._numbers(frame)[:, 0]
        np.testing.assert_array_equal(values, x.astype(str).astype(float))
        np.testing.assert_array_equal(values.astype(x.dtype), x)


def test_tokenizer_keeps_neighbours():
    x = np.array([[1234567.], [1234567.125]], dtype="float32")
    assert FieldTokenizer().fit_transform(x)[1].tolist() == [[1], [2]]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dtype", ["float16", "float32", "Float32", "category"])
def test_short_fractional_keys_in_both_directions(kind, dtype):
    x = pd.DataFrame({"c": [.1, .9]})
    narrow = x.astype("float32").astype(dtype)
    for train in (narrow, x, x.astype(str)):
        pre = kind(categorical_features=[0]).fit(train)
        same(pre, narrow, x)
        same(pre, narrow, x.astype(str))
        assert pre.transform(x.assign(c=.1000000001))[1][0, 0] == 0


@pytest.mark.parametrize("kind", KINDS)
def test_saved_long_keys(kind):
    x = pd.DataFrame({"c": np.float32([.1, .9])})
    meta, arrays = kind(categorical_features=[0]).fit(x.astype(float)).get_state()
    meta.pop("same_values", None)
    assert kind.from_state(meta, arrays).transform(x)[1].tolist() == [[1], [2]]


@pytest.mark.parametrize("missing", [pd.NA, None])
def test_foreign_decimals_are_numbers(missing):
    x = pd.DataFrame({"cost": [Decimal("1.2"), missing]})
    pd.testing.assert_frame_equal(as_table(Table(x)), pd.DataFrame({"cost": [1.2, np.nan]}))
    assert x.cost.dtype == object


def test_foreign_days_are_dates():
    x = pd.DataFrame({"d": [date(2024, 1, 2), None, date(2024, 1, 5)]})
    pre = TabularPreprocessor().fit(Table(x))
    assert pre.numeric_idx_ == [0]
    same(pre, x.assign(d=pd.to_datetime(x.d)), Table(x))


def test_object_numbers_depend_on_the_container():
    x = pd.DataFrame({"cost": [Decimal("1.2"), 3, 4.5, None]})
    with pytest.warns(UserWarning, match=r"'cost'.*astype\(float\).*astype\(\"category\"\)"):
        assert TabularPreprocessor().fit(x).categorical_idx_ == [0]
    assert TabularPreprocessor().fit(x.to_numpy()).numeric_idx_ == [0]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dates", [pd.date_range("2024", periods=4), pd.to_timedelta(range(4))])
def test_numeric_dates_in_categories_and_objects(kind, dates):
    x = pd.DataFrame({"d": dates})
    pre = kind().fit(x)
    same(pre, x, x.astype("category"))
    same(pre, x, x.astype(object))


@pytest.mark.parametrize("kind", KINDS)
def test_numbers_or_text_in_a_date_column(kind):
    x = pd.DataFrame({"d": pd.date_range("2024", periods=4)})
    pre = kind.from_state(*kind().fit(x).get_state())
    with pytest.warns(UserWarning, match="'d'.*seconds.* since 1970.*pd.to_datetime.*ms") as seen:
        pre.transform(x.assign(d=1000))
    assert len(seen) == 1
    for value in ("2024-01-01", x.d[0].date()):
        with pytest.raises(ValueError, match="'d'.*pd.to_datetime"):
            pre.transform(x.assign(d=value))


@pytest.mark.parametrize("kind", KINDS)
def test_object_cells_in_a_numeric_column(kind):
    x = pd.DataFrame({"v": [1., np.nan, 3., 4.], "d": pd.date_range("2024", periods=4)})
    pre = kind().fit(x)
    same(pre, x.iloc[[3]], x.iloc[3].to_frame().T)
    for missing in (pd.NA, pd.NaT, None):
        same(pre, x, x.assign(v=pd.Series([1., missing, 3., 4.], dtype=object)))


@pytest.mark.parametrize("kind", KINDS)
def test_masked_features(kind):
    x = np.ma.array([[1], [-9999], [2]], mask=[[0], [1], [0]])
    expected = np.array([[1.], [np.nan], [2.]])
    same(kind().fit(expected), x, expected)


@pytest.mark.parametrize("x,hint", [({"a": [1]}, "pd.DataFrame"), ([{"a": 1}], "pd.DataFrame"),
                                   (np.arange(3), "reshape"), (pd.Series([1]), "iloc")])
def test_not_a_table(x, hint):
    with pytest.raises(ValueError, match=hint):
        TabularPreprocessor().fit(x)


def test_an_array_of_booleans_with_gaps_still_holds_categories():
    x = np.array([[True], [None], [False]], dtype=object)
    assert TabularPreprocessor().fit(x).categorical_idx_ == [0]


def test_rare_fractions_have_the_same_onehot_codes():
    x = pd.DataFrame({"c": [.1, .1, .2, .3]})
    pre = TabularPreprocessor(categorical_features=[0], cat_encoding="onehot",
                              onehot_max_categories=2, cat_min_count=2).fit(x.astype("f"))
    assert pre.rare_keys_ == {0: ["0.2", "0.3"]}
    same(pre, x, x.astype("f"))
    same(pre, x, x.astype(str))


@pytest.mark.parametrize("dtype", ["M8[D]", "m8[h]"])
def test_masked_times(dtype):
    x = np.ma.array([[1], [2]], mask=[[0], [1]], dtype=dtype)
    np.testing.assert_array_equal(np.isnat(as_table(x)), x.mask)
