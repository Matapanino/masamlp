"""What a column means to the network at the edges: constant in ``fit``, unknown, or named twice."""

from __future__ import annotations

import json
import warnings
from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor, MasaSurvival
from masamlp.data.preprocessing import TabularPreprocessor, _shortest, as_matrix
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


def same(pre, a, b, atol=0):
    for left, right in zip(pre.transform(a), pre.transform(b), strict=True):
        np.testing.assert_allclose(left, right, rtol=0, atol=atol)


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


def test_shortest_decimal():
    half = np.arange(65536, dtype="uint16").view("float16")
    bits = np.random.default_rng(0).integers(0, 2**31 - 2**24, 100_000, dtype="uint32")
    powers = np.arange(255, dtype="uint32") << 23
    for x in (half[np.isfinite(half)], np.concatenate([bits, powers]).view("float32")):
        values = _shortest(x.astype(float), x.dtype)
        texts = [str(v) if abs(v) < 1e16 else np.format_float_scientific(v) for v in x]
        np.testing.assert_array_equal(values, np.array(texts, dtype=float))
        np.testing.assert_array_equal(values.astype(x.dtype), x)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("values", [
    np.arange(1, 41) / 10, np.arange(40) * 8 + 123456792, np.arange(40) / 1024,
    1e6 + np.arange(40) / 8,
])
def test_one_number_in_two_types(kind, values):
    x = pd.DataFrame({"n": np.arange(40), "v": values.astype(float)})
    narrow = x.astype({"v": "float32"})
    for train in (x, narrow):
        pre = kind.from_state(*kind().fit(train).get_state())
        same(pre, x, narrow, atol=1e-5)
        if train is narrow:  # pandas widens a row of integers and floats
            same(pre, narrow.iloc[[3]], narrow.iloc[3].to_frame().T)
            same(pre, narrow, narrow.to_numpy())


@pytest.mark.parametrize("scaler", ["quantile", "midrank"])
@pytest.mark.parametrize("fitted", ["float32", "Float32"])
def test_half_precision_after_single(scaler, fitted):
    x = pd.DataFrame({"v": (np.arange(1, 41) / 10).repeat(3)})  # 37.4 is 37.40625 in float16
    pre = TabularPreprocessor(scaler).fit(x.astype("float32").astype(fitted))
    same(pre, x, x.astype("float16"))


@pytest.mark.parametrize("values", [np.arange(1, 41) / 10, np.arange(1, 41) / 1024 + 1])
def test_categories_in_half_precision_after_single(values):
    x = pd.DataFrame({"c": values})
    same(TabularPreprocessor(categorical_features=[0]).fit(x.astype("float32")), x,
         x.astype("float16"))


@pytest.mark.parametrize("kind", KINDS)
def test_an_array_that_widened_single_precision(kind):
    x = pd.DataFrame({"v": (np.arange(1, 41) / 10).repeat(3), "n": np.arange(120)})
    wide = x.astype({"v": "float32"}).to_numpy()
    assert wide.dtype == float
    pre = kind.from_state(*kind().fit(wide).get_state())
    same(pre, wide, x.to_numpy(), atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_widened_cells_after_a_fit_on_decimals(kind):
    x = pd.DataFrame({"v": (np.arange(1, 41) / 10).repeat(3), "w": np.arange(120) / 100 + 5000,
                      "n": np.arange(120)})
    narrow = x.astype({"v": "float32", "w": "float32"})
    pre = kind.from_state(*kind().fit(x).get_state())
    same(pre, x, narrow.to_numpy(), atol=.02)  # float64, as the integers need
    same(pre, x[7:8], narrow.iloc[7].to_frame().T, atol=.02)
    same(pre, x[7:8], narrow.assign(t="a").iloc[7:8, :3].astype(object), atol=.02)


def test_a_widened_column_of_large_decimals():
    x = pd.DataFrame({"v": np.r_[np.arange(60000, 69999, 40) + .3, np.nan]})  # 65520.296875
    same(TabularPreprocessor().fit(x), x, x.astype("float32").astype(float), atol=1e-4)


def test_doubles_that_single_precision_holds_are_themselves():
    x = pd.DataFrame({"v": [.1, .5, 2048.125, 1.0009765625, 1e6 + .125, 2.**24, np.inf, np.nan]})
    pre = TabularPreprocessor("none").fit(x)
    np.testing.assert_array_equal(pre._numbers(x), x)


def test_a_fraction_behind_the_first_rows():
    x = pd.DataFrame({"v": np.r_[np.nan, np.arange(1000.) % 7, (np.arange(1, 41) / 10).repeat(30)]})
    pre = TabularPreprocessor().fit(x)
    same(pre, x, x.astype("float32"))


@pytest.mark.parametrize("later", ["object", "category"])
def test_objects_and_categories_after_single_precision(later):
    # The text makes the place of a column differ from its place among the numbers.
    x = pd.DataFrame({"t": ["a", "b"] * 60, "v": (np.arange(1, 41) / 10).repeat(3)})
    pre = TabularPreprocessor().fit(x.astype({"v": "float32"}))
    same(pre, x, x.astype({"v": later}))


def test_narrow_types_are_fitted_as_they_are():
    x = pd.DataFrame({"v": (np.arange(1, 41) / 10).astype("float32")})
    same(TabularPreprocessor().fit(x), x, x.astype(float))
    np.testing.assert_array_equal(TabularPreprocessor().fit_transform(x)[0],
                                  TabularPreprocessor().fit_transform(x.astype(float))[0])
    # float32 holds each of these, but not the one between them.
    even = pd.DataFrame({"v": 2.**24 + 2 * np.arange(40)})
    out = TabularPreprocessor().fit(even).transform(pd.DataFrame({"v": 2.**24 + np.arange(3)}))[0]
    assert out[0] < out[1] < out[2]
    # A number that float16 cannot hold is no missing one.
    pre = TabularPreprocessor("standard").fit(x.astype("float16"))
    with pytest.warns(UserWarning, match="100% .*column 'v' is above"):
        assert pre.transform(x.astype(float) * 1e6)[0].max() > 1e5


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
        # pandas 1 widens category levels. Text must spell the actual fitted key.
        text = train.astype(float).astype(str) if (
            dtype == "category" and train is narrow and train.c.cat.categories.dtype == float
        ) else x.astype(str)
        same(pre, narrow, text)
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
    for table in (x, Table(x), x.to_numpy()):
        num, cat = TabularPreprocessor("none").fit_transform(table)
        np.testing.assert_allclose(num[:, 0], [1.2, 1.2])
        assert cat.shape == (2, 0)
    assert x.cost.dtype == object


@pytest.mark.parametrize("kind", KINDS)
def test_decimal_categories_in_every_table(kind):
    texts = ["0.00", "1.50", "10.00", "20.0", "Infinity"] * 3
    x = pd.DataFrame({"rate": [Decimal(t) for t in texts], "city": list("abcde") * 3})
    for train in (x, x.to_numpy(), Table(x)):
        pre = kind(categorical_features=[0, 1]).fit(train)
        assert 0 not in pre.transform(x)[1]
        for later in (x.to_numpy(), x.astype({"rate": float}), Table(x)):
            same(pre, x, later)
        same(pre, x[:1], x[:1].to_numpy())
    # No float holds these two apart.
    near = pd.DataFrame({"id": [Decimal("0.1000000000000000001"), Decimal("0.1")]})
    assert len(set(kind(categorical_features=[0]).fit_transform(near)[1][:, 0])) == 2
    # A model from before still holds the text of the decimals.
    meta, arrays = kind(categorical_features=[0]).fit(x[["rate"]].astype(str)).get_state()
    meta.pop("same_values", None)
    old = kind.from_state(meta, arrays)
    assert old.transform(x[["rate"]])[1][:5, 0].min() > 0
    assert old.transform(pd.DataFrame({"rate": [Decimal("1.5")]}))[1].tolist() == [[0]]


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


def former(pre):
    """As 0.23 saved it."""
    meta, arrays = pre.get_state()
    for name in ("same_values", "dates", "decimal_categories", "held"):
        meta.pop(name, None)
    return type(pre).from_state(json.loads(json.dumps(meta)), arrays)


@pytest.mark.parametrize("kind", KINDS)
def test_former_models_read_as_before(kind):
    v = np.arange(1, 41) / 10
    old = former(kind(categorical_features=[]).fit(np.c_[v, v]))
    masked = np.ma.array(np.c_[v, v], mask=np.arange(80).reshape(40, 2) % 3 == 0)
    same(old, masked, masked.data)
    narrow = pd.DataFrame({"a": v, "b": v}).astype("float32")
    same(old, narrow, narrow.astype(float))
    same(old, narrow.astype(object), narrow.astype(float))
    costs = pd.DataFrame({"c": [Decimal(f"{a:.2f}") for a in v]})
    old = former(kind(categorical_features=[0]).fit(costs.astype(str)))
    assert old.transform(costs)[1].min() > 0
    same(old, Table(costs), costs)
    same(old, costs.to_numpy(), costs)


@pytest.mark.parametrize("kind", KINDS)
def test_former_models_keep_what_was_unknown(kind):
    v = np.round(1 + np.arange(1, 41) / 1024, 7)
    x = pd.DataFrame({"c": v})
    pre = kind(categorical_features=[0]).fit(x)
    known = former(pre).transform(x.astype("float32"))[1] == pre.transform(x)[1]
    np.testing.assert_array_equal(known.all(axis=1), v.astype("float32") == v)
    same(pre, x, x.astype("float32"))


def test_training_goes_on_with_the_reading_of_the_former_model(monkeypatch):
    r = np.random.default_rng(0)
    x, y = np.ma.array(r.normal(size=(60, 2)), mask=r.random((60, 2)) < .3), np.arange(60) % 2
    seen, transform = [], TabularPreprocessor.transform
    monkeypatch.setattr(TabularPreprocessor, "transform",
                        lambda self, X: seen.append(transform(self, X)[0]) or transform(self, X))
    for model, target in ((MasaClassifier, y), (MasaSurvival, np.c_[1. + y, y])):
        settings = dict(n_epochs=1, device="cpu", random_state=0)
        old = model(**settings).fit(x.data, target)
        old.preprocessor_ = former(old.preprocessor_)
        seen.clear()
        new = model(**settings).fit(x, target, init_model=old)
        new.predict(x)
        assert len(seen) > 1
        for inputs in seen:  # a survival model sorts its rows
            np.testing.assert_array_equal(np.sort(inputs, axis=0), np.sort(seen[0], axis=0))


@pytest.mark.parametrize("ask", ["category", object])
def test_fractions_of_a_narrow_category_in_a_wider_one(ask):
    exact = pd.Series(np.arange(1, 41) / 1024 + 1)
    pre = TabularPreprocessor(categorical_features=[0]).fit(pd.DataFrame({"c": exact.astype("f")}))
    assert (pre.transform(pd.DataFrame({"c": exact.astype(ask)}))[1] > 0).all()


def test_short_levels_of_a_double_category_keep_their_digits():
    sizes = np.arange(1, 40, 2) / 64  # float16 holds them all, and pandas 1 has no narrow levels
    x = pd.DataFrame({"c": pd.Categorical(np.tile(sizes, 3))})
    pre = TabularPreprocessor().fit(x)
    assert pre.categories_[0] == sorted(map(str, sizes))
    same(pre, x, pd.DataFrame({"c": x["c"].cat.add_categories([.1])}))
    long = pd.DataFrame({"c": pd.Categorical(np.arange(1, 41) / 7)})
    assert TabularPreprocessor().fit(long).categories_[0] == sorted(map(str, np.arange(1, 41) / 7))


def test_a_day_beyond_the_nanoseconds():
    x = pd.DataFrame({"until": [date(2024, 1, 1), date(9999, 12, 31)] * 10})
    TabularPreprocessor().fit(Table(x)).transform(Table(x))


@pytest.mark.parametrize("first", [[True, None], [Decimal("1.1"), Decimal("2.5")], ["a", 1]])
def test_a_gap_behind_a_column_of_objects(first):
    x = pd.DataFrame({"a": pd.Series(first * 10, dtype=object), "v": np.arange(20.)})
    x.loc[3, "v"] = np.nan
    pre = TabularPreprocessor("standard").fit(x.to_numpy())
    alone = TabularPreprocessor("standard").fit_transform(x[["v"]])[0]
    np.testing.assert_array_equal(pre.transform(x.to_numpy())[0][:, pre.numeric_idx_.index(1)],
                                  alone[:, 0])


def test_edges_of_dates_give_no_warning_about_numbers():
    x = pd.DataFrame({"d": pd.date_range("2024", periods=40)})
    model = MasaRegressor(n_epochs=1, device="cpu", num_embedding="ple", random_state=0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.fit(x, np.arange(40.), ple_bins={"d": x.d.iloc[[0, 20, 39]].to_numpy()})
    assert not [w for w in seen if "held dates" in str(w.message)]
