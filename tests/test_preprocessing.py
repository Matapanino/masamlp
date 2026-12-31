import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp.data.preprocessing import TabularPreprocessor


def test_auto_categorical_detection_and_encoding():
    df = pd.DataFrame({"num": [1.0, 2.0, 3.0], "cat": ["a", "b", "a"]})
    pre = TabularPreprocessor(numeric_scaler="none").fit(df)
    x_num, x_cat = pre.transform(df)
    assert x_num.shape == (3, 1) and x_cat.shape == (3, 1)
    assert pre.cat_cardinalities_ == [3]  # a, b + reserved unknown slot
    assert x_cat[:, 0].tolist() == [1, 2, 1]


def test_unseen_and_missing_categories_map_to_zero():
    df = pd.DataFrame({"cat": ["a", "b", "a"]})
    pre = TabularPreprocessor().fit(df)
    _, x_cat = pre.transform(pd.DataFrame({"cat": ["c", None, "b"]}))
    assert x_cat[:, 0].tolist() == [0, 0, 2]


def test_numeric_nan_median_impute():
    X = np.array([[1.0], [np.nan], [3.0]])
    pre = TabularPreprocessor(numeric_scaler="none").fit(X)
    x_num, _ = pre.transform(X)
    assert x_num[1, 0] == pytest.approx(2.0)


def test_quantile_scaling_is_bounded_and_monotone():
    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(500, 1))  # heavily skewed
    pre = TabularPreprocessor(numeric_scaler="quantile").fit(X)
    z, _ = pre.transform(X)
    assert np.all(np.isfinite(z))
    assert np.abs(z).max() < 6.0
    order = np.argsort(X[:, 0])
    assert np.all(np.diff(z[order, 0]) >= 0)


def test_constant_column_maps_to_zero():
    X = np.ones((50, 1))
    pre = TabularPreprocessor(numeric_scaler="quantile").fit(X)
    z, _ = pre.transform(X)
    assert np.allclose(z, 0.0)


def test_standard_and_robust_scaling():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    z_std, _ = TabularPreprocessor(numeric_scaler="standard").fit(X).transform(X)
    assert z_std.mean() == pytest.approx(0.0, abs=1e-6)
    z_rob, _ = TabularPreprocessor(numeric_scaler="robust").fit(X).transform(X)
    assert z_rob[1, 0] < 0 < z_rob[2, 0]


def test_ndarray_input_gets_generated_names():
    X = np.zeros((5, 3))
    pre = TabularPreprocessor().fit(X)
    assert pre.feature_names_in_ == ["0", "1", "2"]
    with pytest.raises(ValueError, match="features"):
        pre.transform(np.zeros((5, 2)))


def test_explicit_categorical_by_name_and_index():
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
    pre = TabularPreprocessor(categorical_features=["a"]).fit(df)
    assert pre.categorical_idx_ == [0]
    pre2 = TabularPreprocessor(categorical_features=[1]).fit(df)
    assert pre2.categorical_idx_ == [1]


def test_rssc_scaling_bounded_and_constant_safe():
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.lognormal(size=(200, 1)), np.ones((200, 1))], axis=1)
    pre = TabularPreprocessor(numeric_scaler="rssc").fit(X)
    z, _ = pre.transform(X)
    # smooth clip keeps everything in (-3, 3); constant columns stay 0.
    assert np.all(np.abs(z[:, 0]) < 3.0)
    assert np.allclose(z[:, 1], 0.0)
    order = np.argsort(X[:, 0])
    assert np.all(np.diff(z[order, 0]) >= 0)


def test_onehot_encoding_realmlp_style():
    df = pd.DataFrame({"num": [1.0, 2.0, 3.0], "tri": ["a", "b", "c"], "bin": ["p", "q", "p"]})
    pre = TabularPreprocessor(numeric_scaler="none", cat_encoding="onehot").fit(df)
    x_num, x_cat = pre.transform(df)
    assert x_cat.shape == (3, 0)
    assert pre.cat_cardinalities_ == []
    assert pre.transform_width() == (1 + 3 + 1, 0)  # num + 3-way one-hot + binary +-1
    np.testing.assert_array_equal(x_num[:, 1:4], np.eye(3, dtype=np.float32))
    np.testing.assert_array_equal(x_num[:, 4], np.array([1.0, -1.0, 1.0], dtype=np.float32))
    # unknown / missing become all-zeros (0 for the binary column)
    x_new, _ = pre.transform(pd.DataFrame({"num": [1.0], "tri": ["zzz"], "bin": [None]}))
    np.testing.assert_array_equal(x_new[0, 1:], np.zeros(4, dtype=np.float32))


def test_hybrid_encoding_splits_by_cardinality():
    df = pd.DataFrame({
        "num": np.arange(20.0),
        "small": ["a", "b", "c", "d"] * 5,             # 4 categories -> one-hot
        "big": [f"c{i}" for i in range(20)],           # 20 categories -> embedding
    })
    pre = TabularPreprocessor(numeric_scaler="none", cat_encoding="hybrid",
                              onehot_max_categories=9).fit(df)
    x_num, x_cat = pre.transform(df)
    assert x_num.shape == (20, 1 + 4)  # numeric + 4-way one-hot
    assert x_cat.shape == (20, 1) and pre.cat_cardinalities_ == [21]
    assert pre.transform_width() == (5, 1)
    restored = TabularPreprocessor.from_state(*pre.get_state())
    b_num, b_cat = restored.transform(df)
    np.testing.assert_array_equal(x_num, b_num)
    np.testing.assert_array_equal(x_cat, b_cat)


def test_onehot_state_roundtrip():
    df = pd.DataFrame({"num": [1.0, 2.0, 3.0, 4.0], "cat": ["a", "b", "c", "a"]})
    pre = TabularPreprocessor(numeric_scaler="rssc", cat_encoding="onehot").fit(df)
    restored = TabularPreprocessor.from_state(*pre.get_state())
    a_num, _ = pre.transform(df)
    b_num, _ = restored.transform(df)
    np.testing.assert_array_equal(a_num, b_num)
    assert restored.transform_width() == pre.transform_width()


def test_state_roundtrip():
    df = pd.DataFrame({"num": [1.0, np.nan, 3.0], "cat": ["a", "b", "a"]})
    pre = TabularPreprocessor().fit(df)
    meta, arrays = pre.get_state()
    restored = TabularPreprocessor.from_state(meta, arrays)
    a_num, a_cat = pre.transform(df)
    b_num, b_cat = restored.transform(df)
    np.testing.assert_array_equal(a_num, b_num)
    np.testing.assert_array_equal(a_cat, b_cat)


def test_standard_scaler_on_values_too_small_for_a_standard_deviation():
    x = np.random.default_rng(0).random((50, 2))
    x[:, 1] *= 1e-170
    scaled, _ = TabularPreprocessor(numeric_scaler="standard").fit(x).transform(x)
    assert np.isfinite(scaled).all()


def test_midrank_gives_equal_values_the_middle_of_their_ranks():
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame({
        "binary": np.repeat([0.0, 1.0], [2400, 1600]),
        "count": np.repeat([0.0, 1.0, 5.0], [1000, 2000, 1000]),
        "imputed": np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n)),
        "smooth": rng.normal(size=n),
        "constant": 3.0,
        "kind": np.repeat(["a", "b", "c"], [400, 2000, 1600]),
    })
    pre = TabularPreprocessor("midrank", cat_encoding="onehot").fit(df)
    z = pre.transform(df)[0]
    normal = torch.distributions.Normal(0, 1)

    def ppf(u):
        return float(normal.icdf(torch.tensor(u)))

    assert z[0, 0] == pytest.approx(ppf(0.3), abs=0.01)
    assert z[-1, 0] == pytest.approx(ppf(0.8), abs=0.01)
    assert [z[i, 1] for i in (0, 2000, -1)] == pytest.approx(
        [ppf(0.125), 0.0, ppf(0.875)], abs=0.01)
    assert np.abs(z[df["imputed"].isna(), 2]).max() < 0.1
    # Without ties it is the default transform, except for the outermost values.
    default = TabularPreprocessor("quantile").fit(df).transform(df)[0]
    inner = np.abs(default[:, 3]) < 3
    np.testing.assert_allclose(z[inner, 3], default[inner, 3], atol=1e-6)
    assert np.abs(z).max() < 3.3
    assert (z[:, 4] == 0).all()
    assert z[0, 5:].tolist() == [1.0, 0.0, 0.0]  # one-hot columns are not ranked

    outside = df.iloc[:2].assign(smooth=[-1e9, 1e9], binary=[-1.0, 0.5])
    z = pre.transform(outside)[0]
    assert z[0, 3] == -z[1, 3] == pytest.approx(ppf(0.5 / 1000), abs=1e-4)
    assert z[0, 0] < ppf(0.3) < z[1, 0] < ppf(0.8)
    again = TabularPreprocessor.from_state(*pre.get_state())
    np.testing.assert_array_equal(again.transform(df)[0], pre.transform(df)[0])


def test_midrank_of_few_rows():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    z = TabularPreprocessor("midrank").fit_transform(df)[0][:, 0]
    np.testing.assert_allclose(z, -z[::-1], atol=1e-6)
    assert (np.diff(z) > 0).all() and z[-1] < 1.2


def test_midrank_without_numeric_columns():
    df = pd.DataFrame({"kind": ["a", "b", "a"]})
    assert TabularPreprocessor("midrank").fit_transform(df)[0].shape == (3, 0)


@pytest.mark.parametrize("value", [1e20, 1e160, 1e308])
def test_rssc_keeps_its_bound_for_huge_values(value):
    x = np.random.default_rng(0).normal(size=(300, 1))
    x[0], x[1] = value, -value
    z, _ = TabularPreprocessor(numeric_scaler="rssc").fit_transform(x)
    np.testing.assert_allclose(z[:2, 0], [3.0, -3.0])
    assert np.abs(z[2:]).max() < 3.0


@pytest.mark.parametrize("numeric_missing", ["impute", "indicator"])
@pytest.mark.parametrize("with_floats", [False, True])
def test_missing_values_of_nullable_columns(numeric_missing, with_floats):
    df = pd.DataFrame({"n": pd.array([1, None, 3, 7], dtype="Int64")})
    if with_floats:
        df["x"] = [0.5, 1.5, None, 2.5]
        df["y"] = pd.array([0.5, None, 1.5, None], dtype="Float64")
    pre = TabularPreprocessor("standard", numeric_missing=numeric_missing).fit(df)
    same = TabularPreprocessor("standard", numeric_missing=numeric_missing).fit(df.astype(float))
    np.testing.assert_array_equal(pre.transform(df)[0], same.transform(df.astype(float))[0])


@pytest.mark.parametrize("missing", ["?", " "])
def test_numbers_read_as_text(missing):
    values = [" 1,234.50 ", "-2.25"] + list(map(str, range(17))) + [missing, None]
    df = pd.DataFrame({"paid": values})
    with pytest.warns(UserWarning, match="paid.*1,234.50.*pd.to_numeric") as seen:
        pre = TabularPreprocessor().fit(df)
    assert pre.categorical_idx_ == [0]
    text = str(seen[0].message)
    assert "thousands=, decimal= and na_values=" in text and '.astype("category")' in text


FORMS = ["${:,.2f}", "{:.1f}%", "-€{:,.0f}", "{:.2f} ", "$ {:.2f}", "{:.1f} %", "{:.2f}€",
         "$-{:.2f}"]


@pytest.mark.parametrize("form", FORMS)
def test_amounts_and_shares_are_numbers_as_text_too(form):
    df = pd.DataFrame({"paid": [form.format(v) for v in np.linspace(900, 9000, 40)]})
    with pytest.warns(UserWarning, match="paid.*pd.to_numeric"):
        TabularPreprocessor().fit(df)


def _said_of_numbers(cells):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        TabularPreprocessor().fit(pd.DataFrame({"x": cells}))
    return any("looks like numbers" in str(w.message) for w in seen)


def test_numbers_as_text_in_a_long_table_with_a_decimal_comma_or_marks_for_missing():
    rng = np.random.default_rng(0)
    share = rng.integers(0, 1000, 20_000) / 10  # only 1,000 different ones
    counts = rng.lognormal(5, 1.2, 20_000).astype(int)  # a few above 999
    assert _said_of_numbers([f"{v}%" for v in share])
    assert _said_of_numbers([f"{v:,}" for v in counts])
    comma = [f"{v:,.2f}".translate(str.maketrans(",.", ".,")) for v in share[:200] * 90]
    assert _said_of_numbers(comma) and _said_of_numbers([f"{i},12" for i in range(50)])
    amounts = [f"{v:.2f}" for v in rng.uniform(0, 90, 200)]
    assert _said_of_numbers(["?", "n/a"] * 20 + amounts)
    assert not _said_of_numbers([f"v{i}" for i in range(20)] + amounts)
    assert not _said_of_numbers([f"{v}%" for v in rng.choice([5, 10, 25], 20_000)])


def test_what_the_user_made_a_category_is_no_number_as_text():
    codes = pd.Series([f"{i}.50" for i in range(100)])
    assert _said_of_numbers(codes) and not _said_of_numbers(codes.astype("category"))


@pytest.mark.parametrize("values", [
    [f"{i:05d}" for i in range(50)], [str(i) for i in range(50)],
    [f"1.2.{i}" for i in range(50)], ["1.0", "2.0"] * 25,
    [f"{i}.5" for i in range(19)], ["0.1"] + list(map(str, range(19))),
    [f"192.168.100.{i}" for i in range(100, 150)],
    list(pd.date_range("2020-01-01", periods=30).astype(str)), list(np.arange(30) + 0.5),
])
def test_no_numeric_text_notice(values):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        TabularPreprocessor().fit(pd.DataFrame({"code": values}))
        TabularPreprocessor(categorical_features=["code"]).fit(
            pd.DataFrame({"code": [f"{i}.5" for i in range(20)]})
        )
    assert not any("pd.to_numeric" in str(w.message) for w in seen)


def test_column_error_names_up_to_five_of_each_or_just_order():
    X = pd.DataFrame(np.ones((3, 6)), columns=list("abcdef"))
    pre = TabularPreprocessor().fit(X)
    prefix = "DataFrame columns must match the fitted names and order"
    with pytest.raises(ValueError, match=prefix + ".*missing.*'a'.*'e'.*unexpected.*'u'.*'y'") as e:
        pre.transform(X.set_axis(list("uvwxyz"), axis=1))
    assert "'f'" not in str(e.value) and "'z'" not in str(e.value)
    with pytest.raises(ValueError, match=prefix + ".*only the order"):
        pre.transform(X.iloc[:, ::-1])


def test_nineteen_text_cells_and_a_number_are_too_few():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TabularPreprocessor().fit(pd.DataFrame({"code": [f"{i}.5" for i in range(19)] + [1]}))
