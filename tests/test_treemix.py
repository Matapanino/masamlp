"""TreeMix against the recipe in docs/parameters.md, and its decisions at each cutoff."""

import copy
import pickle
import subprocess
import sys
import warnings
import weakref
from math import ceil
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.metrics import log_loss, mean_squared_error

import masamlp as mlp

lgb = pytest.importorskip("lightgbm")  # after torch
NET = {"n_epochs": 8, "model_params": {"hidden_sizes": (12, 12)}}
TREES = {"n_estimators": 8, "min_child_samples": 5}
SMALL = dict(n_rounds=0, bandwidths=[1.0, 3.0], ridges=[0.01], selection_rows=128,
             max_centers=128)


@pytest.fixture(autouse=True)
def small_kernel(monkeypatch):
    monkeypatch.setattr("masamlp.treemix.xrfm_params",
                        lambda: dict(mlp.xrfm_params(), model_params=SMALL))


def _model(classifier=True, **kwargs):
    cls = mlp.TreeMixClassifier if classifier else mlp.TreeMixRegressor
    return cls(**dict(dict(network_params=NET, tree_params=TREES, device="cpu", random_state=7),
                      **kwargs))


def _guide(classifier, X, y, n, new, settings):
    # The two snippets in the guide, with smaller models and explicit seeds.
    task = "classification" if classifier else "regression"
    kind = mlp.MasaClassifier if classifier else mlp.MasaRegressor
    tree = lgb.LGBMClassifier if classifier else lgb.LGBMRegressor
    common = dict(device="cpu", random_state=7)
    train, valid = X[:n], X[n:]
    yt, yv = y[:n], y[n:]
    params = mlp.realmlp_td_params(task)
    params["model_params"].update(NET["model_params"])
    params["n_epochs"] = NET["n_epochs"]
    net = kind(**params, **common, snapshots="cycle", early_stopping_rounds="cycle")
    net.fit(train, yt, eval_set=[(valid, yv)])
    trees = tree(**settings, learning_rate=0.05, num_leaves=63, colsample_bytree=0.8,
                 subsample=0.8, subsample_freq=1, n_jobs=1, verbose=-1, random_state=7)
    trees.fit(train, yt, eval_set=[(valid, yv)], callbacks=[lgb.early_stopping(200, verbose=False)])

    def predict(model, rows):
        return model.predict_proba(rows) if classifier else model.predict(rows)

    def loss(p):
        return log_loss(yv, p) if classifier else np.sqrt(mean_squared_error(yv, p))

    p_net = predict(net, valid)
    p_trees = predict(trees, valid).astype("float32")
    grid = [0, 0.25, 0.5, 0.75, 1]
    share = min(grid, key=lambda s: loss((1 - s) * p_net + s * p_trees))
    kernel = kind(**mlp.xrfm_params(), **common, model_params=SMALL).fit(train, yt)
    p_two = (1 - share) * p_net + share * p_trees
    p_kernel = predict(kernel, valid)
    losses = {s: loss((1 - s) * p_two + s * p_kernel) for s in grid}
    k = min(losses, key=losses.get)
    if n > 4000 and losses[k] > 0.995 * losses[0]:
        k = 0

    net_all = net.refit(X, y)
    rounds = ceil(trees.best_iteration_ * len(X) / n)
    trees_all = tree(**{**trees.get_params(), "n_estimators": rounds}).fit(X, y)
    r = 0.75 if n > 3000 else 0.5
    new_net = (1 - r) * predict(net, new) + r * predict(net_all, new)
    new_trees = (1 - r) * predict(trees, new) + r * predict(trees_all, new)
    result = (1 - share) * new_net + share * new_trees
    if k:
        if n <= 4000:
            kernel_all = kernel.refit(X, y)
        else:
            width = kernel.model_.refit_params()["settings"]["bandwidth"]
            kernel_all = kind(**mlp.xrfm_params(), **common,
                              model_params=dict(SMALL, bandwidths=[width])).fit(X, y)
        result = (1 - k) * result + k * predict(kernel_all, new)
    return result, k, losses[k], loss(p_trees)


@pytest.mark.filterwarnings("ignore:The argument 'eval_set' is deprecated")
@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("n", [250, 4001])
@pytest.mark.parametrize("categories", [False, True])
def test_guide(classifier, n, categories, tmp_path):
    x = np.random.default_rng(5).normal(size=(n + 140, 4))
    y = x[:, 0] - x[:, 1] + 0.4 * x[:, 2] ** 2
    if classifier:
        y = np.array(["z", "a", "g"])[np.digitize(y, [-0.5, 0.5])]
    else:
        y *= 1000  # rounding the refit mixture in a different dtype now matters
    if categories:
        x = pd.DataFrame(x, columns=list("abcd"))
        x["d"] = pd.Categorical(np.where(x.d > 0, "hot", "cold"))
    X, y, new = x[:-20], y[:-20], x[-20:]
    settings = dict(TREES, n_estimators=100 if categories else 40)
    expected, k, score, tree_loss = _guide(classifier, X, y, n, new, settings)
    model = _model(classifier, tree_params=settings)
    model.fit(X[:n], y[:n], eval_set=[(X[n:], y[n:])])
    assert model.validation_scores_["trees"] == pytest.approx(tree_loss)
    if n > 4000 and categories:
        assert "trees_refit" in model.weights_
    assert k > 0  # exercise both ways of fitting the second kernel
    assert model.weights_["xrfm_refit"] == k
    assert model.validation_scores_["with_xrfm"] == pytest.approx(score)
    method = "predict_proba" if classifier else "predict"
    actual = getattr(model, method)(new)
    assert np.max(abs(expected - actual)) < 1e-6
    model.save_model(tmp_path)
    loaded = type(model).load_model(tmp_path)
    np.testing.assert_array_equal(getattr(loaded, method)(new), actual)
    assert loaded.weights_ == model.weights_
    assert loaded.validation_scores_ == model.validation_scores_


def _stub_fit(monkeypatch, n, net=1, trees=-1, kernel=2, xrfm="auto"):
    calls = []
    X = np.arange(n + 3).reshape(-1, 1)
    y = np.zeros(len(X))

    def fit(self, rows, labels, **kwargs):
        name = "network" if self.model == "realmlp" else "xrfm"
        if name == "xrfm":
            assert not kwargs.get("eval_set")
            if len(rows) > n:
                assert self.model_params["bandwidths"] == [3.0]
                name = "search"
        calls.append(name)
        self.preprocessor_ = mlp.data.preprocessing.TabularPreprocessor().fit(rows)
        self.n_features_in_, self.feature_names_in_ = 1, np.array(["0"])
        self.model_ = SimpleNamespace(refit_params=lambda: {"settings": {"bandwidth": 3.0}})
        self.predict = lambda val: np.full(len(val), net if name == "network" else kernel)
        return self

    def refit(self, rows, labels):
        np.testing.assert_array_equal(rows, X)
        calls.append("refit" if self.model == "xrfm" else "network_refit")
        return self

    def fit_tree(self, rows, labels, **kwargs):
        if len(rows) == n:
            calls.append("trees")
            assert self.n_estimators == 5000 and self.n_jobs == 1
            assert kwargs["callbacks"][0].stopping_rounds == 200
        else:
            calls.append("trees_refit")
            assert self.n_estimators == ceil(13 * (n + 3) / n)
            np.testing.assert_array_equal(rows, X)
        booster = SimpleNamespace(predict=lambda val, **kw: np.full(len(val), trees))
        return SimpleNamespace(booster_=booster, best_iteration_=13)

    monkeypatch.setattr(mlp.MasaRegressor, "fit", fit)
    monkeypatch.setattr(mlp.MasaRegressor, "refit", refit)
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", fit_tree)
    model = _model(False, tree_params=None, xrfm=xrfm)
    model.fit(X[:n], y[:n], eval_set=(X[n:], y[n:]))
    assert sum(model.weights_.values()) == 1
    assert len(model.models_) == len(model.weights_)
    return model.weights_, calls


@pytest.mark.parametrize("n,r", [(3000, 0.5), (3001, 0.75)])
def test_refit_share_and_rounding(monkeypatch, n, r):
    weights, calls = _stub_fit(monkeypatch, n)
    assert weights == dict(network=(1-r)/2, network_refit=r/2, trees=(1-r)/2, trees_refit=r/2)
    assert calls == ["network", "trees", "xrfm", "network_refit", "trees_refit"]


@pytest.mark.parametrize("n,last", [(4000, "refit"), (4001, "search")])
def test_kernel_alone_skips_both_refits(monkeypatch, n, last):
    weights, calls = _stub_fit(monkeypatch, n, trees=2, kernel=0)
    assert weights == {"xrfm_refit": 1}
    assert calls == ["network", "trees", "xrfm", last]


@pytest.mark.parametrize("n,error,keep", [(4000, .996, True), (4001, .996, False),
                                          (4001, .995, True)])
def test_kernel_gain_in_rmse(monkeypatch, n, error, keep):
    weights, calls = _stub_fit(monkeypatch, n, trees=2, kernel=error)
    assert ("xrfm_refit" in weights) == keep
    assert ("refit" in calls or "search" in calls) == keep


@pytest.mark.parametrize("n,option,include", [(10000, "auto", True), (10001, "auto", False),
                                              (10001, True, True), (10000, False, False)])
def test_auto_and_ties_skip_tree_refit(monkeypatch, n, option, include):
    weights, calls = _stub_fit(monkeypatch, n, trees=1, kernel=1, xrfm=option)
    assert ("xrfm" in calls) == include
    assert list(weights) == ["network", "network_refit"]
    assert "trees_refit" not in calls and "search" not in calls


def test_tree_alone_skips_network_refit(monkeypatch):
    weights, calls = _stub_fit(monkeypatch, 60, trees=0)
    assert list(weights) == ["trees", "trees_refit"]
    assert "network_refit" not in calls


def test_kernel_share_after_trees(monkeypatch):
    weights, _ = _stub_fit(monkeypatch, 60, net=1, trees=1, kernel=-3)
    assert weights == {"network": .375, "network_refit": .375, "xrfm_refit": .25}


def _shares(monkeypatch, *values):
    shares = iter(values)
    monkeypatch.setattr(mlp.treemix, "_share", lambda *args: next(shares))


def test_mixed_table_and_refits(monkeypatch, capsys):
    _shares(monkeypatch, .5, .25)
    x = pd.DataFrame({
        "数字[:": pd.array([1, None, 3, 4] * 40, dtype="Int64"),
        "category": pd.Categorical([1, 2] * 80),
        "bool": pd.array([True, False, None, True] * 40, dtype="boolean"),
        "text": ["x", None, "y", "x"] * 40,
        "date": pd.date_range("2020-01-01", periods=160),
    }, index=[1] * 160)
    y = np.tile([100, -1], 80)
    valid = x[-40:].copy()
    valid["category"] = pd.Categorical([2, 3] * 20)
    seen = []
    fit = lgb.LGBMClassifier.fit

    def spy(self, rows, labels, **kwargs):
        seen.append(rows)
        if "eval_set" in kwargs:
            seen.append(kwargs["eval_set"][0][0])
        return fit(self, rows, labels, **kwargs)

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", spy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _model(verbose=1).fit(x[:120], y[:120].astype("int32"),
                                      eval_set=(valid, y[120:]))
    assert not any("restore_best" in str(w.message) or "no validation" in str(w.message)
                   for w in caught)
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 7 and "shares" in lines[-1]
    for rows in seen:
        assert [i for i, t in enumerate(rows.dtypes) if isinstance(t, pd.CategoricalDtype)] == [
            1, 2, 3]
        assert rows.iloc[0, 4] == x.date.iloc[0 if len(rows) > 40 else 120].timestamp()
        assert pd.isna(rows.iloc[1, 0]) and pd.isna(rows.iloc[1, 3])
    assert seen[1].iloc[:, 1].isna().sum() == 20
    assert len(seen[2].iloc[:, 1].cat.categories) == 3
    for key in ("network", "network_refit", "xrfm_refit"):
        assert model.models_[key].preprocessor_.categorical_idx_ == [1, 2, 3]
    np.testing.assert_array_equal(model.classes_, [-1, 100])
    np.testing.assert_array_equal(model.feature_names_in_, x.columns)
    assert model.n_features_in_ == 5
    with pytest.raises(ValueError, match="order"):
        model.predict(valid.iloc[:, ::-1])


def test_rare_levels_and_tree_only_roundtrip(monkeypatch, tmp_path):
    _shares(monkeypatch, 1)
    x = pd.DataFrame({"id": np.arange(120) % 20, "数[": np.arange(120)})
    y = np.where(x.id % 2, "yes", "no")
    params = dict(NET, categorical_features=["id"], cat_min_count=10)
    with pytest.warns(UserWarning, match="cat_min_count") as caught:
        model = _model(network_params=params, xrfm=False).fit(x[:90], y[:90],
                                                               eval_set=(x[90:], y[90:]))
    assert sum("cat_min_count" in str(w.message) for w in caught) == 1
    assert len(model.models_["trees"].pandas_categorical[0]) == 20
    model.save_model(tmp_path)
    assert len(list(tmp_path.rglob("*.txt"))) == 2
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    with pytest.raises(ValueError, match="TreeMixClassifier.load_model"):
        mlp.TreeMixRegressor.load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict_proba(x), model.predict_proba(x))
    expected = model.classes_[model.predict_proba(x).argmax(1)]
    np.testing.assert_array_equal(loaded.predict(x), expected)
    with pytest.raises(ValueError, match="order"):
        loaded.predict(x.iloc[:, ::-1])
    with pytest.raises(ValueError, match="features"):
        loaded.predict(x.to_numpy()[:, :1])


@pytest.mark.parametrize("objects", [False, True])
def test_pickle_and_parallel(monkeypatch, tmp_path, objects):
    _shares(monkeypatch, .5, .25)
    x = np.random.default_rng(4).normal(size=(150, 3))
    if objects:
        x = x.astype(object)
        x[:, 1] = np.tile(["a", "b", None], 50)
    y = np.array(["x", "a", "b"] * 50)
    model = _model().fit(x[:120], y[:120], eval_set=(x[120:], y[120:]))
    p = model.predict_proba(x)
    np.testing.assert_array_equal(model.classes_, ["a", "b", "x"])
    model.save_model(tmp_path)
    for other in (pickle.loads(pickle.dumps(model)), copy.deepcopy(model),
                  mlp.TreeMixClassifier.load_model(tmp_path)):
        np.testing.assert_array_equal(other.predict_proba(x), p)
    result = joblib.Parallel(n_jobs=2)(joblib.delayed(model.predict_proba)(x) for _ in range(2))
    for values in result:
        np.testing.assert_array_equal(values, p)


def test_optional_dependency(monkeypatch, tmp_path):
    code = "import masamlp,sys; assert 'lightgbm' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)
    _shares(monkeypatch, 0)
    x = np.arange(180).reshape(-1, 2)
    y = np.arange(90) % 2
    model = _model(xrfm=False).fit(x[:60], y[:60], eval_set=(x[60:], y[60:]))
    model.save_model(tmp_path)
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    monkeypatch.setattr(mlp.MasaClassifier, "fit", lambda *a, **kw: pytest.fail("trained"))
    with pytest.raises(ImportError, match="pip install lightgbm"):
        _model().fit(x, y, eval_set=(x, y))
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict_proba(x), model.predict_proba(x))


def test_validation_before_training(monkeypatch):
    monkeypatch.setattr(mlp.MasaClassifier, "fit", lambda *a, **kw: pytest.fail("trained"))
    x = np.arange(20).reshape(-1, 1)
    y = np.arange(20) % 2
    for invalid in (None, [], [(x, y)] * 2, ((x, y), (x, y)), [(x, y, y)]):
        with pytest.raises(ValueError, match="one .*pair"):
            _model().fit(x, y, eval_set=invalid)
    with pytest.raises(ValueError, match="labels not present"):
        _model().fit(x, y, eval_set=(x, y + 1))
    with pytest.raises(ValueError, match="one output"):
        _model(False).fit(x, np.column_stack((y, y)), eval_set=(x, y))
    with pytest.raises(ValueError, match="xrfm"):
        _model(xrfm="no").fit(x, y, eval_set=(x, y))
    with pytest.raises(TypeError, match="sample_weight"):
        _model().fit(x, y, eval_set=(x, y), sample_weight=y)


def test_sklearn():
    assert is_classifier(clone(_model()))
    assert is_regressor(clone(_model(False)))
    assert clone(_model()).get_params() == _model().get_params()


def test_calibration():
    pytest.importorskip("sklearn", minversion="1.8")
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    x = np.random.default_rng(0).normal(size=(150, 4))
    y = np.where(x[:, 0] > 0, "yes", "no")
    model = _model().fit(x[:80], y[:80], eval_set=(x[80:110], y[80:110]))
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="temperature")
    calibrated.fit(x[110:], y[110:])
    np.testing.assert_allclose(calibrated.predict_proba(x).sum(axis=1), 1, atol=1e-6)


def test_drops_unused_fits_and_input(monkeypatch):
    import gc

    fits = []
    original = mlp.MasaClassifier.fit

    def track(self, *args, **kwargs):
        fits.append(weakref.ref(self))
        return original(self, *args, **kwargs)

    _shares(monkeypatch, 1, 0)
    monkeypatch.setattr(mlp.MasaClassifier, "fit", track)
    x = np.random.default_rng(5).normal(size=(100, 3))
    y = np.arange(100) % 2
    inputs = weakref.ref(x), weakref.ref(y)
    model = _model().fit(x[:80], y[:80], eval_set=(x[80:], y[80:]))
    del x, y
    gc.collect()
    assert len(fits) == 2 and list(model.models_) == ["trees", "trees_refit"]
    assert all(ref() is None for ref in [*fits, *inputs])


def test_user_table_warning_once(monkeypatch):
    _shares(monkeypatch, .5, .25)
    x = pd.DataFrame({"id": np.arange(180) % 20, "v": np.arange(180)})
    y = np.arange(180) % 2
    params = dict(NET, categorical_features=["id"], cat_min_count=20)
    with pytest.warns(UserWarning) as caught:
        _model(network_params=params).fit(x[:120], y[:120], eval_set=(x[120:], y[120:]))
    messages = [str(w.message) for w in caught]
    assert sum("cat_min_count" in m for m in messages) == 1
    assert not any("restore_best" in m or "no validation rows" in m for m in messages)


def test_soft_labels():
    x = np.arange(50).reshape(-1, 1)
    with pytest.raises(ValueError, match="hard class labels"):
        _model().fit(x, np.linspace(0, 1, 50), eval_set=(x, np.arange(50) % 2))


def test_validation_can_omit_a_class(monkeypatch):
    _shares(monkeypatch, .5)
    x = np.random.default_rng(10).normal(size=(140, 3))
    y = np.array([8, -4, 100] * 40)
    with pytest.warns(UserWarning, match="too few") as caught:
        model = _model(xrfm=False).fit(x[:120], y, eval_set=(x[120:], np.full(20, 8)))
    assert len(caught) == 1
    np.testing.assert_array_equal(model.classes_, [-4, 8, 100])
    assert model.predict_proba(x).shape == (140, 3)
    # Like a network fitted on an array, accept a frame with arbitrary names.
    np.testing.assert_array_equal(model.predict_proba(pd.DataFrame(x, columns=list("abc"))),
                                  model.predict_proba(x))


def test_date_with_missing_validation_column(monkeypatch):
    _shares(monkeypatch, .5)
    x = pd.DataFrame({"time": pd.date_range("2024-01-01", periods=100),
                      "value": np.arange(100)})
    valid = x[-30:].copy()
    valid["time"] = None
    y = np.arange(100) % 2
    model = _model(xrfm=False).fit(x[:70], y[:70], eval_set=(valid, y[70:]))
    assert model.models_["network_refit"].preprocessor_.categorical_idx_ == []
    assert np.isfinite(model.predict_proba(valid)).all()


@pytest.mark.filterwarnings("ignore:column 'c' holds dates")
@pytest.mark.parametrize("levels", [
    pd.interval_range(0, 4).to_list(), pd.date_range("2020-01-01", periods=4).to_list(),
    [b"a", b"b", b"c", b"d"], [1.5, 2.0, 3.0, 4.0],
])  # fmt: skip
def test_saves_categories_of_any_kind(monkeypatch, tmp_path, levels):
    _shares(monkeypatch, .5)
    s = np.arange(120) % 4
    x = pd.DataFrame({"c": pd.Categorical.from_codes(s, levels), "v": np.arange(120.0) % 7})
    y = s % 2
    model = _model(xrfm=False).fit(x[:90], y[:90], eval_set=(x[90:], y[90:]))
    p = model.predict_proba(x)
    assert abs(p[1] - p[0]).max() > .01
    model.save_model(tmp_path)
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict_proba(x), p)
    # The same values in a column of another dtype, as after reading a file again.
    np.testing.assert_array_equal(loaded.predict_proba(x.astype({"c": object})), p)


def test_a_loaded_model_keeps_its_settings_and_moves(monkeypatch, tmp_path):
    _shares(monkeypatch, .5, .25)
    x = np.random.default_rng(3).normal(size=(120, 3))
    y = np.arange(120) % 2
    model = _model().fit(x[:90], y[:90], eval_set=(x[90:], y[90:]))
    model.save_model(tmp_path)
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    ours, theirs = model.get_params(), loaded.get_params()
    assert theirs.pop("network_params")["n_epochs"] == ours.pop("network_params")["n_epochs"]
    assert theirs == ours
    devices = []
    monkeypatch.setattr(mlp.MasaClassifier, "predict_proba",
                        lambda self, rows: devices.append(self.device) or np.ones((len(rows), 2)))
    loaded.set_params(device="cuda").predict_proba(x)
    assert devices == ["cuda"] * 3


def test_settings_that_cannot_be_saved(monkeypatch, tmp_path):
    _shares(monkeypatch, 0)
    x = np.arange(180).reshape(-1, 2)
    y = np.arange(90) % 2
    params = dict(NET, eval_metric=["logloss", mlp.make_metric(lambda a, b: 0.0, name="own")])
    model = _model(network_params=params, xrfm=False)
    model.fit(x[:60], y[:60], eval_set=(x[60:], y[60:]))
    with pytest.warns(UserWarning, match="network_params"):
        model.save_model(tmp_path)
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict_proba(x), model.predict_proba(x))
    assert loaded.network_params is None and loaded.tree_params == TREES


@pytest.mark.parametrize("name", ["device", "random_state"])
def test_settings_of_all_parts(name):
    x = np.arange(20).reshape(-1, 1)
    with pytest.raises(ValueError, match=f"{name} .*TreeMixClassifier"):
        _model(network_params={name: 0}).fit(x, x[:, 0] % 2, eval_set=(x, x[:, 0] % 2))
