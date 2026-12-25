"""FieldTokenizer: raw columns -> token slots, and back."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from masamlp.data.tokenizer import FieldTokenizer


def _frame(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "few": rng.integers(0, 7, n).astype(float),
            "tenths": rng.integers(-300, 6000, n) / 10,
            "money": rng.integers(10_000, 250_000, n),
            "real": rng.lognormal(size=n),
            "cat": rng.choice(["a", "b", "c"], n),
            "flag": rng.random(n) < 0.3,
        }
    )


def test_decimal_columns_round_trip_exactly():
    df = _frame()
    tok = FieldTokenizer().fit(df)
    _, codes = tok.transform(df)
    assert codes.shape == (len(df), sum(tok.field_slots_)) and codes.min() >= 1
    assert all(codes[:, s].max() < size for s, size in enumerate(tok.cat_cardinalities_))
    back = tok.decode(codes, np.random.default_rng(0))
    assert list(back.columns) == list(df.columns)
    for name in ("few", "tenths", "money"):
        np.testing.assert_allclose(back[name], df[name], rtol=1e-12)
    assert (back["cat"] == df["cat"]).all()
    assert back["flag"].dtype == bool and (back["flag"] == df["flag"]).all()


def test_digit_slots_keep_decimal_meaning():
    df = _frame()
    tok = FieldTokenizer().fit(df)
    # -30.0 .. 599.9 has 6300 levels: hundreds of tenths do not fit one slot,
    # so the last slot is a decimal digit group shared by every leading value.
    slots = dict(zip(df.columns, tok.field_slots_, strict=True))
    assert slots["few"] == slots["cat"] == slots["flag"] == 1
    assert slots["tenths"] == 3 and slots["money"] >= 2
    x = pd.DataFrame({c: df[c].iloc[[0, 0]] for c in df})
    x["tenths"] = [12.3, 312.3]
    _, codes = tok.transform(x)
    start = sum(tok.field_slots_[:1])
    assert codes[0, start] != codes[1, start]
    assert (codes[0, start + 1 : start + 3] == codes[1, start + 1 : start + 3]).all()


def test_float32_input_gets_the_same_digits():
    df = _frame()[["tenths"]]
    tok = FieldTokenizer().fit(df)
    np.testing.assert_array_equal(
        tok.transform(df)[1], FieldTokenizer().fit(df.astype("float32")).transform(df)[1]
    )


def test_continuous_columns_become_quantile_cells():
    df = _frame()[["real"]]
    tok = FieldTokenizer().fit(df)
    _, codes = tok.transform(df)
    order = np.argsort(df["real"].to_numpy(), kind="stable")
    cell = codes[order]
    key = cell[:, 0] * 1000 + (cell[:, 1] if cell.shape[1] > 1 else 0)
    assert (np.diff(key) >= 0).all()
    counts = np.unique(key, return_counts=True)[1]
    assert counts.max() <= 3 * counts.mean()
    back = tok.decode(codes, np.random.default_rng(0))["real"]
    assert back.corr(df["real"], method="spearman") > 0.999


@pytest.mark.parametrize("n,exact", [
    (1000, True), (1000, False), (20_000, True), (20_000, False),
])
def test_values_drawn_from_quantile_bins_follow_the_column(n, exact):
    x = np.random.default_rng(1).lognormal(0, 2, n)
    df = pd.DataFrame({"x": x, "count": np.floor(1e4 * x)})
    tok = FieldTokenizer(exact_numbers=exact).fit(df)
    assert tok.columns_[0]["kind"] == "cells" and (tok.columns_[1]["kind"] == "cells") == exact
    codes = np.repeat(tok.transform(df)[1], 400_000 // n, axis=0)
    back = tok.decode(codes, np.random.default_rng(0))
    for name in df:  # a bin spread evenly from its first to its last value has four times the mean
        assert back[name].mean() == pytest.approx(df[name].mean(), rel=0.05)
        assert back[name].quantile(0.99) == pytest.approx(df[name].quantile(0.99), rel=0.1)
        assert df[name].min() <= back[name].min() and back[name].max() <= df[name].max()
    np.testing.assert_array_equal(tok.transform(back)[1], codes)


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("sign", [1, -1])
def test_one_outlier_is_drawn_as_often_as_it_occurred(sign, exact):
    x = np.random.default_rng(0).uniform(0, 100, 10_000)
    x[0] = 1e6
    df = pd.DataFrame({"x": sign * x})
    tok = FieldTokenizer(exact_numbers=exact).fit(df)
    tok = FieldTokenizer.from_state(json.loads(json.dumps(tok.get_state()[0])), {})
    codes = np.repeat(tok.transform(df)[1], 200, axis=0)
    back = sign * tok.decode(codes, np.random.default_rng(0))["x"]
    # Of 10,000 rows, half a one is the outlier and one lies between it and its neighbour.
    assert (back > 100).sum() / 200 == pytest.approx(1.5, abs=0.2)
    assert back.mean() == pytest.approx(x.mean(), rel=0.1)
    assert back.min() == x.min() and back.max() == 1e6


def test_a_saved_tokenizer_without_quantiles_draws_evenly():
    df = _frame()[["real"]]
    tok = FieldTokenizer().fit(df)
    meta, _ = tok.get_state()
    del meta["columns"][0]["quantiles"], meta["columns"][0]["tails"]
    old = FieldTokenizer.from_state(json.loads(json.dumps(meta)), {})
    edges = np.array(old.columns_[0]["edges"])
    codes = tok.transform(df)[1]
    level = np.searchsorted(edges, df["real"], side="right").clip(max=len(edges) - 1) - 1
    want = edges[level] + np.random.default_rng(0).random(4000) * np.diff(edges)[level]
    np.testing.assert_allclose(old.decode(codes, np.random.default_rng(0))["real"], want)


def test_missing_and_unseen_values():
    df = _frame()
    df.loc[::5, "tenths"] = np.nan
    df.loc[::7, "cat"] = None
    df.loc[3, "real"] = np.inf
    tok = FieldTokenizer().fit(df)
    _, codes = tok.transform(df)
    assert codes.min() >= 1  # missing is an ordinary value when it was fitted
    back = tok.decode(codes, np.random.default_rng(0))
    assert (back["tenths"].isna() == df["tenths"].isna()).all()
    assert (back["cat"].isna() == df["cat"].isna()).all()
    assert np.isnan(back["real"][3])

    new = df.iloc[:3].copy()
    new["cat"] = ["zzz", "a", "b"]
    new["few"] = [np.nan, 100.0, -5.0]  # never missing in fit; outside the range
    _, codes = tok.transform(new)
    cat = sum(tok.field_slots_[:4])
    assert codes[0, cat] == 0 and codes[1, cat] > 0
    assert codes[0, 0] == 0
    assert tok.decode(codes[1:, :], np.random.default_rng(0))["few"].tolist() == [6.0, 0.0]


def test_many_categories_split_into_two_slots():
    keys = [f"k{i:04d}" for i in range(900)]
    df = pd.DataFrame({"c": np.random.default_rng(0).permutation(keys * 3)})
    tok = FieldTokenizer().fit(df)
    assert tok.field_slots_ == [2] and max(tok.cat_cardinalities_) <= 257
    _, codes = tok.transform(df)
    assert (tok.decode(codes, np.random.default_rng(0))["c"] == df["c"]).all()
    assert (tok.transform(pd.DataFrame({"c": ["nope"]}))[1] == 0).all()


def test_small_tables_get_small_vocabularies():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": np.round(rng.normal(size=100), 2)})
    assert max(FieldTokenizer().fit(df).cat_cardinalities_) <= 20


def test_constant_and_empty_columns():
    df = pd.DataFrame({"one": np.ones(50), "nan": np.full(50, np.nan), "x": np.arange(50.0)})
    tok = FieldTokenizer().fit(df)
    _, codes = tok.transform(df)
    back = tok.decode(codes, np.random.default_rng(0))
    assert (back["one"] == 1).all() and back["nan"].isna().all()


def test_state_round_trip():
    df = _frame()
    df.loc[::5, "tenths"] = np.nan
    tok = FieldTokenizer().fit(df)
    meta, arrays = tok.get_state()
    again = FieldTokenizer.from_state(json.loads(json.dumps(meta)), arrays)
    np.testing.assert_array_equal(tok.transform(df)[1], again.transform(df)[1])
    assert again.cat_cardinalities_ == tok.cat_cardinalities_
    assert again.field_slots_ == tok.field_slots_
    with pytest.raises(ValueError, match="names"):
        again.transform(df[df.columns[::-1]])


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16"])
def test_generated_integers_stay_inside_their_dtype(dtype):
    limits = np.iinfo(dtype)
    rng = np.random.default_rng(0)
    values = rng.integers(limits.max // 2, limits.max, 500, endpoint=True).astype(dtype)
    tokens = FieldTokenizer().fit(pd.DataFrame({"a": values}))
    # Every combination of digits, including numbers the table never had.
    sizes = [len(observed) for observed in tokens.columns_[0]["parts"]]
    codes = np.stack(np.meshgrid(*[np.arange(1, n + 1) for n in sizes]), -1).reshape(-1, len(sizes))
    out = tokens.decode(codes, rng)["a"]
    assert out.dtype == dtype and out.min() >= limits.max // 4


@pytest.mark.parametrize("dtype,exact", [("Int64", True), ("UInt8", True), ("Int64", False)])
def test_generated_integers_stay_whole_next_to_missing_cells(dtype, exact):
    limits = np.iinfo(dtype.lower())
    values = np.random.default_rng(0).integers(0, min(limits.max, 10**13), 1000, endpoint=True)
    frame = pd.DataFrame({"a": pd.array(values, dtype=dtype)})
    frame.loc[::10, "a"] = pd.NA
    tokens = FieldTokenizer(exact_numbers=exact).fit(frame)
    assert tokens.columns_[0]["kind"] == "cells"
    out = tokens.decode(tokens.transform(frame)[1], np.random.default_rng(0))["a"]
    assert (out.isna() == frame["a"].isna()).all() and out.dtype == float
    drawn = out.dropna().to_numpy()
    assert (drawn == np.rint(drawn)).all() and drawn.max() <= limits.max


def test_generated_values_of_integer_types_numpy_does_not_know():
    values = np.random.default_rng(0).integers(0, 9, 300)
    frame = pd.DataFrame({"a": pd.arrays.SparseArray(values)})
    tokens = FieldTokenizer().fit(frame)
    out = tokens.decode(tokens.transform(frame)[1], np.random.default_rng(0))["a"]
    np.testing.assert_allclose(out.astype(float), values)


def test_exact_numbers_of_every_numeric_column_with_one_slot():
    df = _frame().assign(age=np.resize(np.arange(18, 98), 4000), spike=lambda d: d["real"])
    df.loc[:2499, "spike"] = 0.0  # most rows share one value, the others are all different
    df.loc[::50, "real"] = np.nan
    today, tok = FieldTokenizer().fit(df), FieldTokenizer(exact_numbers=True).fit(df)
    slots = dict(zip(df.columns, tok.field_slots_, strict=True))
    exact = ["few", "tenths", "money", "real", "spike"]
    assert all(slots[c] == 1 for c in exact)
    # 80 ages have 50 rows each and take two slots: the number would give away the second.
    kept = ["few", "cat", "flag", "age"]
    assert [slots[c] for c in kept] == [
        s for c, s in zip(df.columns, today.field_slots_, strict=True) if c in kept
    ]
    assert slots["age"] > 1
    z, codes = tok.transform(df)
    assert z.shape == (4000, 5) and z.dtype == np.float32
    assert tok.transform_width() == (5, sum(tok.field_slots_))
    assert today.transform(df)[0].shape == (4000, 0)
    for j, name in enumerate(exact):
        seen = df[name].notna().to_numpy()
        ranks = df[name][seen].rank(method="dense")
        assert np.corrcoef(ranks, pd.Series(z[seen, j]).rank(method="dense"))[0, 1] > 0.9999
        assert np.abs(z[:, j]).max() < 3 and (z[~seen, j] == 0).all()
        slot = sum(tok.field_slots_[: list(df.columns).index(name)])
        centers = np.asarray(tok.slot_centers_[slot])
        for code in np.unique(codes[seen, slot]):
            assert centers[code - 1] == pytest.approx(z[seen & (codes[:, slot] == code), j].mean(),
                                                      abs=1e-4)
    assert sum(c is not None for c in tok.slot_centers_) == 5
    assert np.isfinite([c for centers in tok.slot_centers_ if centers for c in centers]).all()
    # The state is JSON, and a value drawn from a bin lies in it (rounding moves whole numbers).
    again = FieldTokenizer.from_state(json.loads(json.dumps(tok.get_state()[0])), {})
    np.testing.assert_array_equal(again.transform(df)[0], z)
    back = again.decode(codes, np.random.default_rng(0))
    money = sum(tok.field_slots_[: list(df.columns).index("money")])
    kept = np.arange(codes.shape[1]) != money
    np.testing.assert_array_equal(tok.transform(back)[1][:, kept], codes[:, kept])


@pytest.mark.parametrize("zeros,tail", [(0.6, 0.25), (0.8, 0.1), (0.92, 0.05)])
def test_the_scale_of_exact_numbers_where_one_value_fills_the_quartiles(zeros, tail):
    x = np.random.default_rng(0).lognormal(0, 3, 4000)
    x[: int(4000 * zeros)] = 0.0
    z = FieldTokenizer(exact_numbers=True).fit_transform(pd.DataFrame({"x": x}))[0][:, 0]
    width = np.quantile(x, 1 - tail) - np.quantile(x, tail)
    np.testing.assert_allclose(z, x / width / np.sqrt(1 + (x / width / 3) ** 2), rtol=1e-5)


def test_exact_numbers_of_repeated_values():
    df = pd.DataFrame({
        "grade": np.repeat([1.0, 2.0, 3.0, 10.0, np.nan], 90), "same": 1.0,
        "two": np.resize([0.0, 1.0], 450),
        # 35 values without a short decimal form: more than sqrt(900), with 25 rows each
        "roots": np.sqrt(np.resize(np.arange(35), 450)),
        "rare": np.r_[np.zeros(448), 1.0, 2.0],  # only the whole range is not empty
    })
    df = pd.concat([df, df], ignore_index=True)
    tok = FieldTokenizer(exact_numbers=True).fit(df)
    assert [col["kind"] for col in tok.columns_] == [*["values"] * 3, "cells", "values"]
    assert tok.field_slots_ == [1] * 5
    # One or two values are told apart without their numbers.
    assert [c is None for c in tok.slot_centers_] == [False, True, True, False, False]
    z, _ = tok.transform(df)
    grade, width = df["grade"], 4.75 - 1.75  # the quartiles
    t = (grade.fillna(2.5) - 2.5) / width
    np.testing.assert_allclose(z[:, 0], t / np.sqrt(1 + (t / 3) ** 2), atol=1e-6)
    np.testing.assert_allclose(np.unique(z[:, 0]), sorted([*tok.slot_centers_[0], 0]), atol=1e-6)
    np.testing.assert_allclose(tok.slot_centers_[4], [0, 0.5 / np.sqrt(1 + 1 / 36),
                                                      1 / np.sqrt(1 + 1 / 9)])
    # A number that fit never saw is read as the closest one, like its token.
    new = df.iloc[:2].assign(grade=[7.0, 99.0])
    known = tok.transform(df.iloc[:2].assign(grade=10.0))
    for got, want in zip(tok.transform(new), known, strict=True):
        np.testing.assert_array_equal(got, want)


def test_exact_numbers_outside_the_fitted_range():
    df = pd.DataFrame({"x": np.random.default_rng(0).normal(size=500)})
    tok = FieldTokenizer(exact_numbers=True).fit(df)
    z, codes = tok.transform(pd.DataFrame({"x": [-1e300, -5.0, 0.0, 5.0, 1e300, np.nan, np.inf]}))
    assert np.isfinite(z).all() and (np.diff(z[:5, 0]) > 0).all() and (z[5:] == 0).all()
    assert codes[:, 0].tolist() == [1, 1, codes[2, 0], 22, 22, 0, 0]


def test_a_number_outside_the_fitted_range_is_read_as_its_end():
    """Its own digits never stood together in a training row."""
    fitted = pd.DataFrame({"v": np.repeat(np.arange(1001), 3)})
    tokenizer = FieldTokenizer().fit(fitted)
    assert tokenizer.columns_[0]["kind"] == "digits"
    codes = tokenizer.transform(pd.DataFrame({"v": [1500, 1000, -7, 0]}))[1]
    assert (codes[0] == codes[1]).all() and (codes[2] == codes[3]).all()


def test_dates_that_an_old_model_read_in_ticks_are_generated_in_ticks():
    ticks = np.arange(10) * 1.6e17
    tokenizer = FieldTokenizer(None).fit(pd.DataFrame({"when": ticks}))
    tokenizer.dtypes_, tokenizer.times_in_seconds_ = ["datetime64[ns]"], False  # as in 0.16
    codes = tokenizer.transform(pd.DataFrame({"when": ticks}))[1]
    rows = tokenizer.decode(codes, np.random.default_rng(0))
    np.testing.assert_allclose(rows["when"], ticks)
