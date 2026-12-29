"""A date or duration column is one number, in seconds."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from masamlp import MasaClassifier, MasaRegressor
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.generative import sample

DAY = 86400.0
RNG = np.random.default_rng(0)


def table(n=60):
    return pd.DataFrame({
        "a": RNG.normal(size=n),
        "t": pd.Timestamp("2020-01-01") + pd.to_timedelta(RNG.permutation(n), unit="D"),
        "k": RNG.choice(["x", "y", "z"], n),
        "b": RNG.normal(size=n),
        "d": pd.to_timedelta(RNG.integers(0, 90, n), unit="min"),
    })


def numbers(column, **settings):
    frame = pd.DataFrame({"t": column})
    pre = TabularPreprocessor("none", **settings).fit(frame)
    assert pre.numeric_idx_ == [0] and pre.categorical_idx_ == []
    return pre.transform(frame)[0][:, 0].tolist()


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
@pytest.mark.parametrize("categorical", ["auto", None, []])
def test_dates_and_durations_in_seconds(unit, categorical):
    settings = {"categorical_features": categorical}
    dates = np.array(["1970-01-02", "NaT", "1969-12-31T12:00", "1970-01-03"], dtype=f"M8[{unit}]")
    assert numbers(dates, **settings) == [DAY, DAY, -DAY / 2, 2 * DAY]  # NaT: the median
    durations = pd.Series(pd.to_timedelta([90.5, None, -30, 60], unit="s"))
    assert numbers(durations, **settings) == [90.5, 60, -30, 60]


def test_submicrosecond_durations():
    long = 86_400_000_000_003_000  # dividing nanoseconds by 1e9 rounds differently
    ticks = np.array([20, 90, 200, 900, -20, long, -long, 0], dtype="timedelta64[ns]")
    ticks[-1] = "NaT"
    frame = pd.DataFrame({"t": ticks})
    pre = TabularPreprocessor().fit(frame)
    seconds = pre._numbers(frame)[:, 0]
    np.testing.assert_array_equal(seconds[:5], np.array([20, 90, 200, 900, -20]) / 1e9)
    assert np.isnan(seconds[-1])
    for unit in ("ns", "us"):
        whole = pd.DataFrame({"t": ticks[5:7].astype(f"timedelta64[{unit}]")})
        expected = np.array([long, -long]) // 1000 / 1e6
        np.testing.assert_array_equal(pre._numbers(whole)[:, 0], expected)
    assert len(np.unique(pre.transform(frame)[0][:4])) == 4


def test_tokenizer_keeps_nanosecond_durations():
    frame = pd.DataFrame({"t": pd.to_timedelta([20, 90, -200, 900], unit="ns")})
    tokens = FieldTokenizer().fit(frame)
    tokens = FieldTokenizer.from_state(*tokens.get_state())
    codes = tokens.transform(frame)[1]
    assert len(np.unique(codes)) == 4
    pd.testing.assert_frame_equal(tokens.decode(codes, RNG), frame)


def test_time_zones_give_the_same_moment():
    here = pd.Series(pd.to_datetime(["1970-01-02 09:00", None, "1970-01-01 09:00"]))
    here = here.dt.tz_localize("Asia/Tokyo")
    assert numbers(here) == numbers(here.dt.tz_convert("America/New_York")) == [DAY, DAY / 2, 0.0]
    assert numbers(here.dt.tz_convert("UTC").dt.tz_localize(None)) == [DAY, DAY / 2, 0.0]
    summer = pd.Series(pd.to_datetime(["2020-10-25 00:30", "2020-10-25 01:30"], utc=True))
    local = numbers(summer.dt.tz_convert("Europe/Berlin").astype(object).to_numpy())
    assert np.diff(local) == pytest.approx(3600, abs=200)  # float32; both are 02:30 there


@pytest.mark.skipif(pd.__version__ < "2", reason="pandas 1 stores nanoseconds only")
def test_dates_beyond_the_range_of_nanoseconds():
    column = np.array(["9999-12-31", "2020-01-01"], dtype="M8[s]")
    np.testing.assert_allclose(numbers(column), [253402214400.0, 1577836800.0], rtol=1e-6)


def test_later_dates_and_the_scaler():
    train = pd.DataFrame({"t": pd.date_range("2020-01-01", periods=100)})
    later = pd.DataFrame({"t": pd.to_datetime(["2020-04-09", "2020-06-01", "2021-01-01"])})
    last, soon, late = TabularPreprocessor().fit(train).transform(later)[0][:, 0]
    assert last == soon == late
    last, soon, late = TabularPreprocessor("standard").fit(train).transform(later)[0][:, 0]
    assert last < soon < late


def test_a_missing_date_has_its_indicator():
    frame = table().assign(t=lambda x: x["t"].where(x.index > 2))
    pre = TabularPreprocessor(numeric_missing="indicator").fit(frame)
    x = pre.transform(frame)[0]
    assert pre.numeric_sources() == ["a", "b", "t", "d", "t"]
    assert x[:, -1].tolist() == [1.0] * 3 + [-1.0] * 57


def test_other_columns_keep_their_position():
    frame = table()
    auto = TabularPreprocessor("none", cat_encoding="onehot").fit(frame)
    assert auto.numeric_sources() == ["a", "b", "t", "d", "k", "k", "k"]
    without = TabularPreprocessor("none").fit(frame.drop(columns=["t", "d"]))
    np.testing.assert_array_equal(auto.transform(frame)[0][:, :2],
                                  without.transform(frame.drop(columns=["t", "d"]))[0])
    # Dates were numbers in their place already where the categories are listed.
    listed = TabularPreprocessor("none", ["k"]).fit(frame)
    assert listed.numeric_sources() == ["a", "t", "b", "d"]


def test_options_reach_the_right_column():
    frame, y = table(), RNG.normal(size=60)
    settings = {"model": "realmlp", "n_epochs": 1, "device": "cpu", "random_state": 0}
    by_name = MasaRegressor(**settings, linear_skip_cols=["b", "t"], num_embedding="plr",
                            num_embedding_cols=["t"], model_params={"hidden_sizes": [8]})
    params = by_name.fit(frame, y).resolved_model_params_
    assert params["linear_skip_idx"] == [1, 2] and params["num_embedding_idx"] == [2]
    position = MasaRegressor(**settings, model_params={"hidden_sizes": [8], "linear_skip_idx": [1]})
    sources = position.fit(frame, y).preprocessor_.numeric_sources()
    assert [sources[i] for i in position.model_.linear_skip_idx] == ["b"]
    groups = [["t", "k"], ["a", "d"], ["b"]]
    grouped = MasaRegressor(**settings, model_params={"hidden_sizes": [8], "tower_groups": groups})
    # a, b, t, d, then the embedding of k
    assert grouped.fit(frame, y).resolved_model_params_["tower_groups"] == [[2, 4], [0, 3], [1]]


def test_a_listed_date_stays_a_category():
    frame = table()
    pre = TabularPreprocessor(categorical_features=["t", "k"]).fit(frame)
    assert pre.cat_cardinalities_ == [61, 4]
    assert TabularPreprocessor.from_state(*pre.get_state()).transform(frame)[1][:, 0].min() == 1


@pytest.mark.parametrize(
    "form", ["%Y-%m-%d", "%Y/%m/%d %H:%M", "%d.%m.%Y", "%m/%d/%y", "%m/%d/%Y", "date", "period"])
@pytest.mark.parametrize("kind", [TabularPreprocessor, FieldTokenizer])
def test_dates_that_became_categories_are_named(form, kind):
    """As pandas.read_csv leaves them: every date to come is an unknown category."""
    frame = table()
    dates = {"date": frame["t"].dt.date, "period": frame["t"].dt.to_period("D")}
    frame["t"] = dates[form] if form in dates else frame["t"].dt.strftime(form)
    frame.loc[3, "t"] = None
    with pytest.warns(UserWarning, match="column 't' .* pd.to_datetime, .* dayfirst=True .* all"):
        kind().fit(frame)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kind(categorical_features=["t", "k"]).fit(frame)
        for other in ("2024", "123-45-6789", "2024-01", "1.2.3"):
            kind().fit(frame.assign(t=["2024-01-01", other] * 30))
        for other in ("7440-44-0", "6.1.7601", "12-34-5678", "10-11-12", "2024-13-01", "0.1.2024"):
            kind().fit(frame.assign(t=other))  # a substance, a version, a number of a part


def test_dates_in_an_object_array():
    frame = table()
    pre = TabularPreprocessor("standard").fit(frame.to_numpy(dtype=object))
    want = TabularPreprocessor("standard").fit(frame).transform(frame)
    for a, b in zip(pre.transform(frame.to_numpy(dtype=object)), want, strict=True):
        np.testing.assert_array_equal(a, b)


def test_a_model_learns_a_trend_and_reads_new_dates(tmp_path):
    n = 400
    day = np.arange(n)
    X = pd.DataFrame({"t": pd.Timestamp("2024-01-01") + pd.to_timedelta(day, unit="D"),
                      "x": RNG.normal(size=n)})
    y = day / 100 + 0.1 * X["x"].to_numpy()
    seen = day % 4 != 0
    model = MasaRegressor(model="grn", model_params={"d": 16, "n_blocks": 1}, n_epochs=60,
                          learning_rate=1e-2, device="cpu", random_state=0)
    model.fit(X[seen], y[seen])
    assert np.corrcoef(model.predict(X[~seen]), y[~seen])[0, 1] > 0.95
    model.save_model(str(tmp_path / "m"))
    loaded = MasaRegressor.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_a_model_from_before_keeps_reading_ticks():
    # 0.16 took a date that was not listed as a category as its stored integer.
    frame = table()[["a", "t", "k"]]
    ticks = frame.assign(t=frame[["t"]].to_numpy(dtype=np.float64)[:, 0])
    meta, arrays = TabularPreprocessor("standard", ["k"]).fit(ticks).get_state()
    del meta["times_in_seconds"]
    old = TabularPreprocessor.from_state(meta, arrays)
    np.testing.assert_array_equal(old.transform(frame)[0], old.transform(ticks)[0])
    assert np.abs(old.transform(frame)[0]).max() < 5
    again = TabularPreprocessor.from_state(*old.get_state())
    np.testing.assert_array_equal(again.transform(frame)[0], old.transform(ticks)[0])


def test_explicit_bins_of_a_date():
    frame = table()[["a", "t"]]
    edges = np.array(["2020-01-01", "2020-01-20", "2020-02-29"], dtype="M8[s]")
    settings = {"model": "realmlp", "num_embedding": "ple", "num_embedding_cols": ["t"],
                "numeric_scaler": "standard", "n_epochs": 1, "device": "cpu", "random_state": 0,
                "model_params": {"hidden_sizes": [8]}}
    dates = MasaRegressor(**settings).fit(frame, frame["a"], ple_bins={"t": edges})
    seconds = MasaRegressor(**settings).fit(frame, frame["a"],
                                            ple_bins={"t": edges.astype(np.int64)})
    bins = dates.resolved_model_params_["_ple_bins"]
    assert bins == seconds.resolved_model_params_["_ple_bins"]
    assert np.abs(bins).max() < 3


@pytest.mark.parametrize("zone", [None, "Asia/Tokyo"])
def test_the_tokenizer_reads_and_writes_dates(zone):
    frame = table(300)[["t", "d"]]
    frame["t"] = frame["t"].dt.tz_localize(zone)
    frame.loc[::7, "d"] = pd.NaT
    tokens = FieldTokenizer().fit(frame)
    assert tokens.categorical_idx_ == []
    codes = tokens.transform(frame)[1]
    assert (codes > 0).all()
    tokens = FieldTokenizer.from_state(*tokens.get_state())
    np.testing.assert_array_equal(tokens.transform(frame)[1], codes)
    pd.testing.assert_frame_equal(tokens.decode(codes, RNG), frame)


def test_a_zone_that_text_cannot_name():
    tz = pytest.importorskip("dateutil.tz")
    frame = pd.DataFrame({"t": pd.Series(pd.date_range("2020", periods=40, tz=tz.tzutc()))})
    tokens = FieldTokenizer().fit(frame)
    back = tokens.decode(tokens.transform(frame)[1], RNG)
    assert (back["t"] == frame["t"]).all()


def test_generated_rows_have_dates():
    frame = table(200)
    model = MasaClassifier(model="gpt", model_params={"d_model": 8, "n_layers": 1, "n_heads": 1},
                           n_epochs=1, device="cpu", random_state=0)
    rows = sample(model.fit(frame, frame["a"] > 0), 20, random_state=0)
    assert rows.dtypes[["t", "d"]].tolist() == frame.dtypes[["t", "d"]].tolist()
    assert rows["t"].dt.year.between(2019, 2021).all()


def test_arrow_duration_matches_numpy_with_missing_cells():
    pa = pytest.importorskip("pyarrow")
    ticks = np.array([20, 90, -200, 900, "NaT"], dtype="m8[ns]")
    frame = pd.DataFrame({"t": ticks})
    arrow = pd.DataFrame({"t": pd.Series(ticks, dtype=pd.ArrowDtype(pa.duration("ns")))})
    for pre in (TabularPreprocessor(), FieldTokenizer()):
        pre.fit(frame)
        for a, b in zip(pre.transform(frame), pre.transform(arrow), strict=True):
            np.testing.assert_array_equal(a, b)


def test_arrow_date32_with_missing_cells():
    pa = pytest.importorskip("pyarrow")
    dates = pd.Series(pd.to_datetime(["1970-01-02", None, "1970-01-04"]))
    frame = pd.DataFrame({"t": dates.dt.date.astype(pd.ArrowDtype(pa.date32()))})
    expected = pd.DataFrame({"t": dates})
    for pre in (TabularPreprocessor(), FieldTokenizer()):
        pre.fit(frame)
        for a, b in zip(pre.transform(expected), pre.transform(frame), strict=True):
            np.testing.assert_array_equal(a, b)
        assert frame["t"].isna().tolist() == [False, True, False]


@pytest.mark.parametrize("off", [0, 1])
def test_sample_keeps_whole_milliseconds(off):
    rng = np.random.default_rng(0)
    ms = rng.integers(0, 400 * 86400 * 1000, 600)
    tenure = pd.Series(pd.to_timedelta(ms, unit="ms").astype("timedelta64[ns]"))
    tenure[0] += pd.Timedelta(off, "ns")  # as from seconds in floats
    X = pd.DataFrame({"tenure": tenure, "g": rng.choice(list("ab"), len(ms))})
    model = MasaClassifier(model="gpt", n_epochs=2, device="cpu", random_state=0)
    model.fit(X, (ms > np.median(ms)).astype(int))
    t = sample(model, 500, random_state=0)["tenure"]
    assert (t.dt.floor("ms") == t).all()
