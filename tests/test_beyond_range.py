"""Many rows beyond one end of the numbers seen in fit."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

import masamlp as mlp
from masamlp.data import preprocessing
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.generative import sample

pytestmark = pytest.mark.filterwarnings("error:in .* of the .* rows, column .*larger loss")

KW = dict(device="cpu", random_state=7, n_epochs=2)


def _notice(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args, **kwargs)
    message, = [str(w.message) for w in caught if "larger loss" in str(w.message)]
    return message


@pytest.mark.parametrize("value,side", [(2, "above"), (-1, "below")])
def test_one_end_across_blocks(monkeypatch, value, side):
    pre = TabularPreprocessor().fit(np.arange(1000)[:, None] % 2)
    monkeypatch.setattr(preprocessing, "_ROWS_AT_ONCE", 6)
    x = np.zeros((201, 1))
    x[:9] = value
    x[9] = 1 - value
    pre.transform(x[:100])
    x[9] = value
    pre.transform(x)
    msg = _notice(pre.transform, x[:200])
    assert "'0'" in msg and "5%" in msg and side in msg and "200 rows" in msg


@pytest.mark.parametrize("n", [30, 200, 1600])
def test_ordinary_splits(n):
    for seed in range(200):
        rng = np.random.default_rng(seed)
        size = n + 5000
        x = np.column_stack((rng.normal(size=size), rng.integers(3, size=size),
                             rng.standard_cauchy(size)))
        TabularPreprocessor("none").fit(x[:n]).transform(x[n:])


def test_chance_and_finite_counts():
    pre = TabularPreprocessor().fit(np.zeros((20, 1)))
    pre.transform(np.r_[np.ones(500), np.zeros(4500)][:, None])
    x = np.full((200, 1), np.nan)
    x[:10] = 1
    x[10:12, 0] = [np.inf, -np.inf]
    pre.fit(np.zeros((40, 1)))
    _notice(pre.transform, x)  # 2 * (10/50)**10
    x[9] = np.inf
    pre.transform(x)
    x[9] = 1
    pre.fit(np.r_[np.zeros(30), np.full(100, np.inf)][:, None])
    pre.transform(x)  # 2 * (10/40)**10
    TabularPreprocessor().fit(np.zeros((40, 5))).transform(np.tile(x, (1, 5)))
    TabularPreprocessor().fit(np.full((100, 1), np.nan)).transform(x)


@pytest.mark.parametrize("end", [0.1, 1e9, 1e-9, -1e9, -1e-9])
def test_precision(end):
    x = np.full((100, 1), end)
    narrow = x.astype("float32")
    TabularPreprocessor().fit(narrow).transform(x)
    pre = TabularPreprocessor().fit(x)
    pre.transform(narrow)
    pre.transform(x + abs(float(np.spacing(np.float32(end)))) * 0.9)
    _notice(pre.transform, x + abs(float(np.spacing(np.float32(end)))) * 2)


@pytest.mark.parametrize("table", ["pandas", "polars", "pyarrow"])
def test_names_and_order(table):
    x = pd.DataFrame(np.zeros((200, 6)), columns=list("abcdef"))
    later = x.copy()
    for j in range(6):
        later.iloc[:30 + 10 * j, j] = (-1)**j
    if table != "pandas":
        module = pytest.importorskip(table)
        convert = module.from_pandas if table == "polars" else module.Table.from_pandas
        x, later = convert(x), convert(later)
    msg = _notice(TabularPreprocessor().fit(x).transform, later)
    assert msg.index("'f'") < msg.index("'e'") < msg.index("'d'")
    assert "40%" in msg and "below" in msg and "above" in msg
    assert "'c'" not in msg and "3 more columns" in msg


def test_dates_durations_and_categories():
    x = pd.DataFrame(dict(day=pd.date_range("2020-01-01", periods=100),
                          wait=pd.to_timedelta(np.arange(100), unit="D"),
                          code=np.arange(100), name=["a"] * 100))
    pre = TabularPreprocessor(categorical_features=["code", "name"]).fit(x)
    pre.transform(x.assign(code=120, name="b"))
    for later in (x.assign(day=pd.Timestamp("2025-01-01"), wait=pd.Timedelta(days=120)),
                  x.assign(day=2e9, wait=120 * 86400)):
        msg = _notice(pre.transform, later)
        assert "2020-04-09" in msg and "99 days" in msg


def _data():
    x = np.random.default_rng(7).normal(size=(200, 3))
    return x, x[:, 0] + x[:, 1], x + 10


@pytest.mark.parametrize("options", [dict(n_ens=2), dict(validation_fraction=0.2),
                                     dict(validation_folds=2, n_ens=2), dict(model="xrfm")])
def test_predictions_and_state(options, tmp_path):
    x, y, later = _data()
    est = mlp.MasaRegressor(**KW, restore_best=True, **options)
    if "validation_fraction" in options:
        _, held = est._hold_out_indices(y, None)
        x[held] = later[held]
    internal = "validation_fraction" in options or "validation_folds" in options
    est.fit(x, y, eval_set=None if internal else [(later, y)])
    for call in (est.predict, est.predict_members, pickle.loads(pickle.dumps(est)).predict):
        _notice(call, later)
    _notice(est.score, later, y)
    est.save_model(tmp_path / "m")
    _notice(mlp.MasaRegressor.load_model(tmp_path / "m").predict, later)
    pre = est.preprocessor_
    meta, arrays = pre.get_state()
    meta.pop("ranges")
    TabularPreprocessor.from_state(meta, arrays).transform(later)
    with pytest.warns(UserWarning, match="larger loss"):
        expected = est.predict(later)
    del pre.ranges_
    np.testing.assert_array_equal(expected.view(np.uint8), est.predict(later).view(np.uint8))


def test_time_order_and_refit():
    x, y, later = _data()
    x[:, 0] = np.arange(len(x))
    est = mlp.MasaRegressor(**KW, restore_best=True)
    fitted = mlp.cross_fit(est, x, y, cv=TimeSeriesSplit(3))
    fitted.out_of_fold(lambda model, rows: model.predict(x[rows]))
    _notice(fitted.predict, later)
    model = clone(est).fit(x, y, eval_set=[(later, y)])
    refit = model.refit(x, y)
    _notice(refit.predict, later)


def test_gpt(tmp_path):
    x, y, later = _data()
    x, later = (pd.DataFrame(a, columns=list("abc")) for a in (x, later))
    model = mlp.MasaClassifier(model="gpt", **KW).fit(x, y > 0, eval_set=[(later, y > 0)])
    _notice(model.predict_proba, later)
    sample(model, 20, given=x[["a"]][:20], random_state=1)
    msg = _notice(sample, model, 20, given=later[["a"]][:20], random_state=1)
    assert "'a'" in msg and "'b'" not in msg
    model.save_model(tmp_path / "g")
    _notice(mlp.MasaClassifier.load_model(tmp_path / "g").predict, later)


@pytest.mark.parametrize("share", [0, 0.5, 1])
def test_trees(monkeypatch, tmp_path, share):
    pytest.importorskip("lightgbm")
    monkeypatch.setattr(mlp.treemix, "_share", lambda *args: share)
    x, y, later = _data()
    model = mlp.TreeMixRegressor(
        network_params={"n_epochs": 16}, tree_params={"n_estimators": 5}, xrfm=False,
        device="cpu", random_state=0,
    ).fit(x, y, eval_set=[(later, y)])
    assert ("network" in model.models_) == (share < 1)
    model.predict(later)  # the refits know these
    later = later + 10
    _notice(model.predict, later)
    model.save_model(tmp_path / "m")
    _notice(mlp.TreeMixRegressor.load_model(tmp_path / "m").predict, later)


def test_realpack():
    x, y, later = _data()
    model = mlp.RealPackRegressor(
        mlp.MasaRegressor(model="realmlp", **KW), n_members=2, top_k=2, selection="greedy",
        member_params=[{}, {"learning_rate": 0.01}],
    ).fit(x, y, eval_set=[(later, y)])
    _notice(model.predict, later)


def test_survival():
    x, y, later = _data()
    target = (np.exp(y), y > -1)
    model = mlp.MasaSurvival(**KW).fit(x, target)
    _notice(model.predict_survival_function, later)
    _notice(model.evaluate, later, target)


def test_mean_of_fits_warns_once():
    x, y, later = _data()
    models = [mlp.MasaRegressor(**KW).fit(x + offset, y) for offset in (0, 1)]
    _notice(mlp.FittedMean(models).predict, later)
