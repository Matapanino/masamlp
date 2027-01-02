"""TreeMix against the recipe in docs/parameters.md, and its decisions at each cutoff."""

import copy
import pickle
import subprocess
import sys
import warnings
import weakref
from decimal import Decimal
from math import ceil
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import cross_val_score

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

    net_all = net
    if n <= 4000 or not share or loss(p_two) <= 0.995 * loss(p_trees):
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
    return result, k, losses[k], loss(p_trees), net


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
    expected, k, score, tree_loss, net = _guide(classifier, X, y, n, new, settings)
    model = _model(classifier, tree_params=settings)
    model.fit(X[:n], y[:n], eval_set=[(X[n:], y[n:])])
    assert model.validation_scores_["trees"] == pytest.approx(tree_loss)
    if n > 4000:  # so few epochs would predict the same without snapshots or early stopping
        assert model.models_["network"].get_params() == net.get_params()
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


def _stub_fit(monkeypatch, n, net=1, trees=-1, kernel=2, xrfm="auto", scores=False):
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
    return (model.weights_, calls) + ((model.validation_scores_,) if scores else ())


@pytest.mark.parametrize("n,r", [(3000, 0.5), (3001, 0.75)])
def test_refit_share_and_rounding(monkeypatch, n, r):
    weights, calls = _stub_fit(monkeypatch, n)
    assert weights == dict(network=(1-r)/2, network_refit=r/2, trees=(1-r)/2, trees_refit=r/2)
    assert calls == ["trees", "network", "xrfm", "network_refit", "trees_refit"]


@pytest.mark.parametrize("n,last", [(4000, "refit"), (4001, "search")])
def test_kernel_alone_skips_both_refits(monkeypatch, n, last):
    weights, calls = _stub_fit(monkeypatch, n, trees=2, kernel=0)
    assert weights == {"xrfm_refit": 1}
    assert calls == ["trees", "network", "xrfm", last]


@pytest.mark.parametrize("n,error,keep", [(4000, .996, True), (4001, .996, False),
                                          (4001, .995, True)])
def test_kernel_gain_in_rmse(monkeypatch, n, error, keep):
    weights, calls, scores = _stub_fit(monkeypatch, n, trees=2, kernel=error, scores=True)
    assert scores["with_xrfm"] == (error if keep else 1)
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


@pytest.mark.parametrize("n,mixed,again", [(4000, .996, True), (4001, .996, False),
                                           (4001, .99, True)])
def test_network_that_adds_little_to_the_trees_keeps_its_first_fit(monkeypatch, n, mixed, again):
    # The trees have the loss 1 and the share 3/4.
    weights, calls = _stub_fit(monkeypatch, n, net=-3 - 4 * mixed, trees=1, xrfm=False)
    assert ("network_refit" in calls) == ("network_refit" in weights) == again
    assert weights["network"] == (.0625 if again else .25)
    assert "trees_refit" in calls


def test_first_fit_alone_predicts_after_loading(monkeypatch, tmp_path):
    _shares(monkeypatch, .5)
    x, y = _rows()
    model = _small(xrfm=False).fit(x, y)
    assert "network_refit" in model.weights_
    del model.models_["network_refit"]
    model.weights_["network"] += model.weights_.pop("network_refit")
    model.save_model(tmp_path / "mix")
    trees = [model.models_[name] for name in ("trees", "trees_refit")]
    table = mlp.treemix._trees(pd.DataFrame(x), [], model._decimals, trees[0].pandas_categorical)
    r = model.weights_["trees_refit"] / .5
    expected = .5 * model.models_["network"].predict_proba(x) + .5 * sum(
        w * model._tree_prediction(t, table) for w, t in zip((1 - r, r), trees, strict=True))
    for mix in (model, mlp.TreeMixClassifier.load_model(tmp_path / "mix")):
        assert list(mix.models_) == ["network", "trees", "trees_refit"]
        np.testing.assert_allclose(mix.predict_proba(x), expected, rtol=1e-6)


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
    for invalid in ([], [(x, y)] * 2, ((x, y), (x, y)), [(x, y, y)] * 2):
        with pytest.raises(ValueError, match="one .*pair"):
            _model().fit(x, y, eval_set=invalid)
    with pytest.raises(ValueError, match="labels not present"):
        _model().fit(x, y, eval_set=(x, y + 1))
    with pytest.raises(ValueError, match="one output"):
        _model(False).fit(x, np.column_stack((y, y)), eval_set=(x, y))
    with pytest.raises(ValueError, match="xrfm"):
        _model(xrfm="no").fit(x, y, eval_set=(x, y))
    with pytest.raises(ValueError, match="0 rows"):
        _model().fit(x[:0], np.array([]), eval_set=(x, y))
    with pytest.raises(ValueError, match="sample_weight.*w_valid"):
        _model().fit(x, y, eval_set=(x, y, y))
    with pytest.raises(ValueError, match="sample_weight.*w_valid"):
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


def _table(column, n=120):
    """A table with this column and noise, and a target that only the column tells."""
    level = np.arange(n) % 4
    noise = np.random.default_rng(1).normal(size=n)
    return pd.DataFrame({"c": column(level), "v": noise}), np.array([5.0, -5.0, 3.0, -3.0])[level]


@pytest.mark.filterwarnings("ignore:column 'c' holds dates")
@pytest.mark.parametrize("days", [pd.date_range("2024-01-01", periods=5),
                                  pd.to_timedelta(np.arange(5), unit="D")])
def test_categories_of_dates_stay_categories(monkeypatch, days):
    _shares(monkeypatch, .5, .25)
    x, y = _table(lambda level: pd.Categorical.from_codes(level, days[:4]))
    valid = x[90:].assign(c=x.c[90:].cat.add_categories([days[4]]))
    model = _model(False).fit(x[:90], y[:90], eval_set=(valid, y[90:]))
    for name in ("network", "network_refit", "xrfm_refit"):
        assert model.models_[name].preprocessor_.categorical_idx_ == [0]
    assert np.isfinite(model.predict(x)).all()


@pytest.mark.parametrize("ours,theirs", [("bool", "int64"), ("float64", "float32"),
                                         ("str", "int64"), ("float64", "category")])
def test_a_category_of_two_types_is_one(monkeypatch, ours, theirs):
    _shares(monkeypatch, .5, .25)
    x, y = _table(lambda level: level > 1 if ours == "bool" else level / 10)
    if ours == "str":
        x["c"] = (x.c * 10).round().astype(int)
    params = dict(NET, categorical_features=["c"])
    model = _model(False, network_params=params)
    other = x.astype({"c": theirs})
    model.fit(x[:90].astype({"c": ours}), y[:90], eval_set=(other[90:], y[90:]))
    levels = 2 if ours == "bool" else 4
    for name in ("network_refit", "xrfm_refit"):
        assert len(model.models_[name].preprocessor_.categories_[0]) == levels
    assert len(model.models_["trees_refit"].pandas_categorical[0]) == levels
    np.testing.assert_array_equal(model.predict(x.astype({"c": ours})), model.predict(other))


DAYS = pd.Series(pd.date_range("2024-01-01", periods=120))
EMPTY = pd.Series([np.nan] * 120)


@pytest.mark.parametrize("a,b", [
    (DAYS, DAYS.dt.tz_localize("UTC")), (DAYS, EMPTY), (EMPTY, DAYS), (DAYS - DAYS[0], EMPTY),
    (DAYS.dt.tz_localize("UTC"), DAYS.dt.tz_localize("Asia/Tokyo")),
    (pd.Series(range(120), dtype="Int64"), EMPTY.astype(object).where(EMPTY.notna(), None)),
])  # fmt: skip
def test_columns_of_two_types(monkeypatch, a, b):
    _shares(monkeypatch, .5, .25)
    noise = np.random.default_rng(1).normal(size=120)
    train, valid = (pd.DataFrame({"c": c, "v": noise}) for c in (a, b))
    params = dict(NET, categorical_features=[])
    model = _model(False, network_params=params)
    model.fit(train[:90], noise[:90], eval_set=(valid[90:], noise[90:]))
    for rows in (train, valid):
        assert np.isfinite(model.predict(rows)).all()
    joined = mlp.treemix._joined(train[:90], valid[90:], [], {})
    for rows, part in ((train[:90], joined[:90]), (valid[90:], joined[90:])):
        np.testing.assert_array_equal(*(mlp.treemix._trees(df, [], {}) for df in (rows, part)))


def _untrained(monkeypatch):
    for kind in (mlp.MasaClassifier, mlp.MasaRegressor):
        monkeypatch.setattr(kind, "fit", lambda *a, **kw: pytest.fail("trained"))


@pytest.mark.parametrize("settings,message", [
    ({"num_iterations": 30}, "'n_estimators'"), ({"num_boost_round": 30}, "'n_estimators'"),
    ({"early_stopping_round": 5}, "'early_stopping_rounds'"),
    ({"n_iter_no_change": 5}, "'early_stopping_rounds'"),
    ({"early_stopping_rounds": None}, "early_stopping_rounds .* 1 or more"),
    ({"early_stopping_rounds": 0}, "early_stopping_rounds .* 1 or more"),
    ({"n_estimators": 0}, "n_estimators .* 1 or more"),
    ({"boosting_type": "dart"}, "dart"), ({"boosting": "dart"}, "dart"),
    ({"class_weight": {"maybe": 2}}, "'maybe'"),
])  # fmt: skip
def test_tree_settings_are_checked_before_training(monkeypatch, settings, message):
    _untrained(monkeypatch)
    x = np.arange(20).reshape(-1, 1)
    y = np.array(["no", "yes"] * 10)
    with pytest.raises(ValueError, match=message):
        _model(tree_params=settings).fit(x, y, eval_set=(x, y))


def test_network_settings_and_targets_are_checked_before_training(monkeypatch):
    _untrained(monkeypatch)
    x = np.arange(20).reshape(-1, 1)
    y = np.arange(20) % 2
    without = dict(NET, snapshots=None, early_stopping_rounds=None)
    with pytest.raises(ValueError, match="restore_best"):
        _model(network_params=without).fit(x, y, eval_set=(x, y))
    with pytest.raises(ValueError, match="hard class labels"):
        _model().fit(x, np.eye(3)[y], eval_set=(x, y))


@pytest.mark.parametrize("own", [{}, {"model_params": {"d": 16, "n_blocks": 1}}])
def test_another_network_brings_its_own_architecture(monkeypatch, own):
    _shares(monkeypatch, 0)
    x = np.random.default_rng(3).normal(size=(120, 3))
    params = {"model": "resnet", "n_epochs": 8, **own}
    model = _model(False, network_params=params, xrfm=False)
    model.fit(x[:90], x[:90, 0], eval_set=(x[90:], x[90:, 0]))
    assert model.models_["network"].model_params == own.get("model_params", {})


def test_validation_target_of_objects(monkeypatch):
    _shares(monkeypatch, .5, .25, .5, .25)
    x = np.random.default_rng(3).normal(size=(120, 3))
    a, b = (_model(False).fit(x[:90], x[:90, 0], eval_set=(x[90:], x[90:, 0].astype(kind)))
            for kind in (float, object))
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


@pytest.mark.parametrize("labels", [["no", "yes"], [1, 2], [-1, 1]])
def test_class_weight_of_the_trees_names_labels(monkeypatch, tmp_path, labels):
    _shares(monkeypatch, 1)
    x = np.random.default_rng(3).normal(size=(400, 3))
    code = (x[:, 0] > 1).astype(int)
    y = np.array(labels)[code]
    weight = {labels[1]: 10}
    model = _model(xrfm=False, tree_params=dict(TREES, class_weight=weight))
    model.fit(x[:300], y[:300], eval_set=(x[300:], y[300:]))
    same = lgb.LGBMClassifier(**dict(TREES, n_estimators=model.models_["trees"].num_trees()),
                              learning_rate=0.05, num_leaves=63, colsample_bytree=0.8,
                              subsample=0.8, subsample_freq=1, n_jobs=1, verbose=-1,
                              random_state=7, class_weight={1: 10}).fit(x[:300], code[:300])
    np.testing.assert_allclose(model.models_["trees"].predict(x), same.predict_proba(x)[:, 1])
    model.save_model(tmp_path)
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    assert loaded.tree_params == model.tree_params
    loaded.set_params(network_params={**loaded.network_params, "class_weight": weight})
    loaded.save_model(tmp_path)
    assert mlp.TreeMixClassifier.load_model(tmp_path).network_params["class_weight"] == weight


def test_trees_alone_check_new_rows(monkeypatch):
    _shares(monkeypatch, 1)
    x, y = _table(lambda level: np.array(["a", "b", "c", "d"], dtype=object)[level])
    model = _model(False, xrfm=False).fit(x[:90], y[:90], eval_set=(x[90:], y[90:]))
    assert list(model.models_) == ["trees", "trees_refit"]
    with pytest.warns(UserWarning, match="no row of column 'c'") as caught:
        model.predict(x.assign(c=x.c.str.upper()))
    assert len(caught) == 1
    with pytest.raises(ValueError, match="'v' is one of numbers"):
        model.predict(x.assign(v="?"))
    with pytest.raises(ValueError, match=r"missing \['v'\]"):
        model.predict(x.rename(columns={"v": "w"}))


def test_named_categories_reach_the_kernel(monkeypatch):
    _shares(monkeypatch, 0, .5)
    x, y = _table(lambda level: level)
    model = _model(False, network_params=dict(NET, categorical_features=["c"]))
    model.fit(x[:90], y[:90], eval_set=(x[90:], y[90:]))
    assert model.models_["xrfm_refit"].preprocessor_.categorical_idx_ == [0]


def test_settings_of_the_trees_are_used(monkeypatch):
    _shares(monkeypatch, 1)
    x = np.random.default_rng(3).normal(size=(120, 3))
    settings = dict(min_child_samples=5, n_estimators=400, early_stopping_rounds=1, n_jobs=3)
    fits, threads = [], []
    stop, predict, fit = lgb.early_stopping, lgb.Booster.predict, lgb.LGBMRegressor.fit
    monkeypatch.setattr(lgb, "early_stopping", lambda n, **kw: fits.append(n) or stop(n, **kw))
    monkeypatch.setattr(lgb.Booster, "predict", lambda self, rows, num_threads=None: (
        threads.append(num_threads) or predict(self, rows, num_threads=1)))
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", lambda self, *a, **kw: (
        fit(self.set_params(n_jobs=1), *a, **kw)))  # several threads can crash a Mac
    model = _model(False, xrfm=False, tree_params=settings)
    model.fit(x[:90], x[:90, 0], eval_set=(x[90:], x[90:, 0])).predict(x)
    assert fits == [1]
    assert threads == [3] * 3


def _string_dtype():
    return getattr(getattr(np, "dtypes", None), "StringDType", lambda: "<U4")()


@pytest.mark.parametrize("dtype", ["<U4", object, "int8", _string_dtype()])
def test_loaded_labels_and_names(monkeypatch, tmp_path, dtype):
    _shares(monkeypatch, .5)
    x = np.random.default_rng(3).normal(size=(120, 3))
    y = np.array(["10", "7"] * 60).astype(int).astype(dtype)
    model = _model(xrfm=False).fit(x[:90], y[:90], eval_set=(x[90:], y[90:]))
    model.save_model(tmp_path)
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    if model.classes_.dtype.kind != "T":  # comes back as a string of fixed width
        assert loaded.classes_.dtype == model.classes_.dtype == loaded.predict(x).dtype
    np.testing.assert_array_equal(loaded.predict(x), model.predict(x))
    # An array gave no names to check.
    frame = pd.DataFrame(x, columns=list("abc"))
    for mix in (model, loaded):
        np.testing.assert_array_equal(mix.predict_proba(frame), model.predict_proba(x))


def test_large_integers_of_an_array_stay_apart(monkeypatch):
    _shares(monkeypatch, 1)
    level = np.arange(120) % 4
    x = np.column_stack([level + 2**60, np.zeros(120)]).astype(object)
    x[:, 0] = [2**60 + int(k) if k else None for k in level]
    y = np.array([5.0, -5.0, 3.0, -3.0])[level]
    params = dict(NET, categorical_features=[0])
    model = _model(False, xrfm=False, network_params=params)
    p = model.fit(x[:90], y[:90], eval_set=(x[90:], y[90:])).predict(x[:4])
    assert len(np.unique(p)) == 4


def test_lightgbm_without_its_library(monkeypatch):
    class Finder:
        def find_spec(self, name, *args):
            if name == "lightgbm":
                raise OSError("Library not loaded: libomp.dylib")

    monkeypatch.delitem(sys.modules, "lightgbm")
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    _untrained(monkeypatch)
    x = np.arange(20).reshape(-1, 1)
    with pytest.raises(ImportError, match="libomp.dylib.*brew install libomp"):
        _model(False).fit(x, x[:, 0], eval_set=(x, x[:, 0]))


@pytest.mark.parametrize("classifier", [False, True])
@pytest.mark.parametrize("frame", [False, True])
def test_holds_out_its_own_validation_rows(monkeypatch, classifier, frame):
    _shares(monkeypatch, .5, .25, .5, .25)
    x = np.random.default_rng(3).normal(size=(120, 3))
    y = np.where(x[:, 0] > .8, "rare", "often") if classifier else x[:, 0]
    if frame:
        x = pd.DataFrame(x, columns=list("abc"), index=np.arange(120) + 5)
    model = _model(classifier, validation_fraction=0.25).fit(x, y)
    # The rows that a network with this seed would hold out.
    kind = mlp.MasaClassifier if classifier else mlp.MasaRegressor
    net = kind(validation_fraction=0.25, random_state=7)
    train, yt, _, eval_set = net._hold_out(x, y, None)
    assert len(eval_set[0][1]) == 30
    same = _model(classifier).fit(train, yt, eval_set=eval_set)
    np.testing.assert_array_equal(model.predict(x), same.predict(x))
    # Rows that the caller gives come first.
    given = _model(classifier, validation_fraction=0.5)
    _shares(monkeypatch, .5, .25)
    np.testing.assert_array_equal(
        given.fit(train, yt, eval_set=eval_set).predict(x), same.predict(x))


def test_tools_that_give_no_validation_rows(monkeypatch, tmp_path):
    x = np.random.default_rng(3).normal(size=(120, 3))
    y = (x[:, 0] > 0).astype(int)
    model = _model(xrfm=False, validation_fraction=0.25)
    assert np.isfinite(cross_val_score(model, x, y, cv=2, scoring="neg_log_loss")).all()
    model.fit(x, y).save_model(tmp_path)
    assert mlp.TreeMixClassifier.load_model(tmp_path).validation_fraction == 0.25
    _untrained(monkeypatch)
    with pytest.raises(ValueError, match="eval_set=.*validation_fraction=0.25"):
        _model().fit(x, y)
    for fraction in (0, 1, "a"):
        with pytest.raises(ValueError, match="between 0 and 1"):
            _model(validation_fraction=fraction).fit(x, y)
    with pytest.raises(ValueError, match="hard class labels"):
        model.fit(x, np.eye(2)[y])
    with pytest.raises(ValueError, match="validation_fraction"):
        _model(network_params=dict(NET, validation_fraction=.2)).fit(x, y, eval_set=(x, y))


def _small(classifier=True, **params):
    return _model(classifier, **{"xrfm": False, "validation_fraction": 0.25, **params})


def _rows():
    x = np.random.default_rng(3).normal(size=(120, 3))
    return x, np.where(x[:, 0] > 0, "yes", "no")


def _fixed_shares(monkeypatch, *shares):
    shares = iter(shares)
    monkeypatch.setattr("masamlp.treemix._share", lambda *args: next(shares))


@pytest.mark.parametrize("name", [
    "num_iterations", "nrounds", "max_iter", "early_stopping_round", "early_stopping",
    "eta", "shrinkage_rate", "num_leaf", "max_leaves", "max_leaf", "max_leaf_nodes",
    "l1_regularization", "l2_regularization", "min_data_per_leaf", "min_sum_hessian_per_leaf",
    "num_threads", "num_thread", "nthread", "nthreads",
])
def test_names_that_would_lose_are_errors(monkeypatch, name):
    monkeypatch.setattr(lgb.LGBMClassifier, "fit", lambda *a, **kw: pytest.fail("trained"))
    with pytest.raises(ValueError, match="under the name"):
        _small(tree_params={name: 5}).fit(*_rows())


def _least_hessian(booster):
    return float(booster.model_to_string().split("[min_sum_hessian_in_leaf: ")[1].split("]")[0])


@pytest.mark.parametrize("counts,settings,least", [
    ((361, 39), {}, 1), ((39, 361), {}, 1),  # the rarer class can be either
    ((360, 40), {}, 0.001),
    ((375, 25), {}, 1), ((376, 24), {}, 0.001),  # too few rows for a leaf to reach 1
    ((345, 30, 25), {}, 0.001),  # only with two classes
    ((361, 39), {"class_weight": {0: 0.01, 1: 0.1}}, 0.001),  # weights scale the hessian
    ((361, 39), {"min_child_weight": 0.5}, 0.5),
    ((361, 39), {"min_sum_hessian_in_leaf": 0.5}, 0.5),
    ((361, 39), {"min_sum_hessian": 0.5}, 0.5),
    ((361, 39), {"min_hessian": 0.5}, 0.5),
])
def test_leaves_with_a_rare_class_need_more_hessian(monkeypatch, tmp_path, counts, settings, least):
    _fixed_shares(monkeypatch, 0.5)
    x = np.random.default_rng(3).normal(size=(500, 3))
    y = np.repeat(np.arange(len(counts)), counts)
    x[:400, 0] += y
    # Only the training rows count: the validation rows are even.
    yv = np.arange(100) % len(counts)
    model = _model(xrfm=False, tree_params={**TREES, **settings})
    model.fit(x[:400], y, eval_set=(x[400:], yv))
    assert set(model.models_) == {"network", "network_refit", "trees", "trees_refit"}
    for name in ("trees", "trees_refit"):
        assert _least_hessian(model.models_[name]) == least
    assert model.tree_params == {**TREES, **settings}
    model.save_model(tmp_path)
    loaded = mlp.TreeMixClassifier.load_model(tmp_path)
    np.testing.assert_array_equal(loaded.predict_proba(x), model.predict_proba(x))


@pytest.mark.parametrize("weight,least", [(3.0, 1), (np.arange(1.0, 401), 0.001)])
def test_row_weights_keep_the_least_hessian(monkeypatch, weight, least):
    # One weight for all rows is no weight. Others were not measured with a rare class.
    _fixed_shares(monkeypatch, 0.5)
    x = np.random.default_rng(3).normal(size=(500, 3))
    y = np.r_[np.repeat([0, 1], (361, 39)), np.arange(100) % 2]
    w = np.full(400, weight) if np.isscalar(weight) else weight
    model = _model(xrfm=False).fit(
        x[:400], y[:400], sample_weight=w, eval_set=[(x[400:], y[400:], w[:100])]
    )
    assert _least_hessian(model.models_["trees"]) == least
    assert _least_hessian(model.models_["trees_refit"]) == least


def test_numbers_keep_the_least_hessian(monkeypatch):
    _fixed_shares(monkeypatch, 0.5)
    x = np.random.default_rng(3).normal(size=(120, 3))
    model = _small(False).fit(x, (x[:, 0] > 1.6).astype(float))
    assert _least_hessian(model.models_["trees"]) == 0.001


@pytest.mark.parametrize("settings,message", [
    ({"boost": "dart"}, "dart"), ({"n_estimators": 10.5}, "whole number"),
    ({"n_estimators": 100.0}, "whole number"),
])
def test_rounds_that_cannot_be_chosen(settings, message):
    with pytest.raises(ValueError, match=message):
        _small(tree_params=settings).fit(*_rows())


@pytest.mark.parametrize("settings", [
    {"num_leaves": 1}, {"metric": "None"}, {"objective": "binar"}, {"objective": "regression"},
    {"class_weight": "balance"}, {"monotone_constraints": [1]}, {"colsample_bytree": 1.5},
    {"objective": lambda y, p: (p - y, np.ones(len(y)))},
])
def test_wrong_tree_settings_end_before_the_network(monkeypatch, settings):
    monkeypatch.setattr(mlp.MasaClassifier, "fit", lambda *a, **kw: pytest.fail("trained"))
    with pytest.raises(Exception, match="(?i)leaves|metric|objective|class_weight|monotone"
                                        "|feature_fraction"):
        _small(tree_params=settings).fit(*_rows())


@pytest.mark.parametrize("settings", [{"boosting_type": "goss"}, {"data_sample_strategy": "goss"}])
def test_goss_draws_its_own_rows(settings):
    assert _small(tree_params={"n_estimators": 8, **settings}).fit(*_rows()).weights_


def test_columns_and_lengths_before_training(monkeypatch):
    monkeypatch.setattr(lgb.LGBMClassifier, "fit", lambda *a, **kw: pytest.fail("trained"))
    x, y = _rows()
    table = pd.DataFrame(x, columns=list("abc"))
    with pytest.raises(ValueError, match="only the order differs"):
        _small().fit(table, y, eval_set=[(table[["b", "a", "c"]], y)])
    with pytest.raises(ValueError, match="X has 120 rows but y has 119"):
        _small().fit(x, y[1:], eval_set=[(x, y)])
    with pytest.raises(ValueError, match="X has 120 rows but y has 119"):
        _small().fit(x, y, eval_set=[(x, y[1:])])
    with pytest.raises(ValueError, match="0 rows"):
        _small().fit(x, y, eval_set=[(x[:0], y[:0])])


@pytest.mark.parametrize("target", [np.linspace(0, 1, 120), np.linspace(-3, 9, 120)])
def test_numbers_for_the_classifier(target):
    x, _ = _rows()
    for pair in (None, [(x, target)]):
        with pytest.raises(ValueError, match="hard class labels.*TreeMixRegressor"):
            _small().fit(x, target, eval_set=pair)


def test_one_pair_in_lists_and_tuples():
    x, y = _rows()
    expected = _small().fit(x, y, eval_set=[(x, y)]).predict_proba(x)
    for pair in ([[x, y]], ((x, y),), (x, y), [x, y]):
        actual = _small().fit(x, y, eval_set=pair).predict_proba(x)
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="one .*pair"):
        _small().fit(x, y, eval_set=[[x, y], [x, y]])


def test_second_fit_leaves_nothing_of_the_first(monkeypatch):
    _fixed_shares(monkeypatch, 0.5, 0.5, 0.5)
    x, y = _rows()
    table = pd.DataFrame(x, columns=list("abc")).assign(t=np.tile(["u", "v"], 60))
    used = _small().fit(table, np.arange(120) % 3).fit(x, y)
    fresh = _small().fit(x, pd.DataFrame({"y": y}))
    np.testing.assert_array_equal(used.classes_, fresh.classes_)
    named = pd.DataFrame(x, columns=list("pqr"))
    np.testing.assert_array_equal(used.predict_proba(named), fresh.predict_proba(x))


def test_interrupted_second_fit_keeps_the_first(monkeypatch):
    _fixed_shares(monkeypatch, 0.5, 0.5)
    x, y = _rows()
    model = _small().fit(x, y)
    expected = model.predict_proba(x)

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(mlp.MasaClassifier, "refit", stop)
    with pytest.raises(KeyboardInterrupt):
        model.fit(pd.DataFrame(x).assign(t="u"), np.arange(120) % 3)
    np.testing.assert_array_equal(model.predict_proba(x), expected)


def test_refit_of_the_trees_knows_the_levels_of_the_validation_rows(monkeypatch):
    _fixed_shares(monkeypatch, 1)
    X = pd.DataFrame({"t": np.repeat(["m", "z", "a"], 60), "v": np.arange(180.0) % 7})
    y = np.repeat([0.0, 1.0, 9.0], 60)
    model = _small(False).fit(X[:120], y[:120], eval_set=(X[90:], y[90:]))
    seen = {}

    def predict(booster, rows):
        seen["refit" if booster is model.models_["trees_refit"] else "first"] = rows
        return np.zeros(len(rows))

    monkeypatch.setattr(model, "_tree_prediction", predict)
    model.predict(X)
    assert seen["first"]["0"].isna().sum() == 60 and not seen["refit"]["0"].isna().any()


def test_advice_that_fits_the_mixture():
    x, y = _rows()
    y[:] = "no"
    y[:20] = "yes"
    for model, expected in ((_small(), False), (mlp.MasaClassifier(
            n_epochs=2, device="cpu", restore_best=True, validation_fraction=0.25), True)):
        with pytest.warns(UserWarning, match="Hold out more rows") as caught:
            model.fit(x, y)
        assert any("cross_fit" in str(w.message) for w in caught) == expected


def test_seed_of_numpy():
    x, y = _rows()
    a, b = (_small(random_state=seed).fit(x, y).predict_proba(x) for seed in (3, np.int64(3)))
    np.testing.assert_array_equal(a, b)


def test_cross_fit_names_the_other_way():
    x, y = _rows()
    with pytest.raises(TypeError, match="cross_val_predict"):
        mlp.cross_fit(_small(), x, y)


@pytest.mark.parametrize("share", [0, 1])
def test_tables_of_other_libraries_keep_their_names(monkeypatch, share):
    _fixed_shares(monkeypatch, share, share)
    x, y = _rows()
    df = pd.DataFrame(x, columns=list("abc")).assign(t=np.tile(["u", "v"], 60))

    def other(df):  # such as polars
        return SimpleNamespace(shape=df.shape, to_pandas=lambda: df)

    expected = _small().fit(df, y, eval_set=(df, y)).predict_proba(df)
    model = _small().fit(other(df), y, eval_set=(other(df), y))
    np.testing.assert_array_equal(model.predict_proba(other(df)), expected)
    with pytest.raises(ValueError, match="only the order differs"):
        model.predict_proba(other(df[["b", "a", "c", "t"]]))


def test_other_tables_after_an_array_fit(monkeypatch):
    _fixed_shares(monkeypatch, 0, 1)
    x, y = _rows()
    model = _small(xrfm=True).fit(x, y)
    table = SimpleNamespace(to_pandas=lambda: pd.DataFrame(x, columns=list("abc")))
    np.testing.assert_array_equal(model.predict_proba(table), model.predict_proba(x))


def test_trees_and_refits_use_the_same_fractional_keys():
    from masamlp.treemix import _joined, _trees

    x = pd.DataFrame({"c": [.1, .2]})
    narrow = x.astype("float32")
    assert _trees(narrow, [0], {})["0"].tolist() == ["0.1", "0.2"]
    for a, b in [(x, narrow), (narrow, x)]:
        assert _trees(_joined(a, b, [0], {}), [0], {})["0"].tolist() == ["0.1", "0.2"] * 2


def test_decimals_of_both_tables_are_one_category():
    from masamlp.treemix import _joined, _trees

    x = pd.DataFrame({"c": [Decimal("1.50"), Decimal("2.00")]})
    for a, b in [(x, x), (x, x.astype(float)), (x.astype(float), x)]:
        trees = _trees(_joined(a, b, [0], {}), [0], {})["0"]
        assert trees.cat.codes.tolist() == [0, 1] * 2


@pytest.mark.parametrize("types", [("float32", "float64"), ("float16", "float32"),
                                   ("float32", "Float32"), ("float64", "float32")])
def test_a_joined_table_keeps_the_precision_of_the_first_fit(types):
    from masamlp.data.preprocessing import TabularPreprocessor
    from masamlp.treemix import _joined

    x = pd.DataFrame({"v": (np.arange(1, 41) / 10).repeat(3)})
    train, valid = map(x.astype, types)
    held = TabularPreprocessor().fit(train).held_
    again = TabularPreprocessor().fit(_joined(train, valid, [], held))
    for later in (train, valid):
        np.testing.assert_allclose(again.transform(later)[0], again.transform(x)[0], atol=1e-6)
    # A number beyond the type of the first rows is no infinite one.
    assert _joined(x.astype("float16"), x * 1e6, [], {0: "float16"})["v"].max() == 4e6


def test_categories_of_numbers_stay_categories_in_a_joined_table():
    """Each table has the levels of its own rows, as after .astype("category") on both."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"shop": rng.integers(0, 90, 240), "v": rng.normal(size=240)})
    train, valid = (X[rows].astype({"shop": "category"}) for rows in (slice(160), slice(160, 240)))
    assert train["shop"].dtype != valid["shop"].dtype
    y = (X["v"] + X["shop"] % 2 > 0.5).astype(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _model().fit(train, y[:160], eval_set=[(valid, y[160:])])
    assert not [w for w in caught if "Python objects" in str(w.message)]


def test_a_widened_table_and_real_decimals_are_joined():
    from masamlp.treemix import _joined

    x = pd.DataFrame({"v": (np.arange(1, 41) / 10).repeat(3)})
    wide = x.astype("float32").astype(float)
    joined = _joined(wide, x, [], {})
    np.testing.assert_array_equal(joined["v"], np.r_[wide["v"], x["v"]])


def test_trees_read_numbers_as_the_first_fit_had_them(tmp_path):
    from masamlp.treemix import _joined

    x, y = _rows()
    x = pd.DataFrame({"v": np.arange(len(x)) % 40 / 10, "w": np.arange(len(x)) % 7})
    narrow = x.astype({"v": "float32"})
    joined = _joined(narrow, x, [], {})
    np.testing.assert_array_equal(joined["v"], np.tile(x["v"], 2))
    model = _small(xrfm=False).fit(narrow, y)
    model.save_model(tmp_path / "mix")
    model = mlp.TreeMixClassifier.load_model(tmp_path / "mix")
    for later in (x, narrow.astype(float)):
        np.testing.assert_array_equal(model.predict_proba(later), model.predict_proba(narrow))


def test_regression_refuses_dates_before_the_trees():
    x, _ = _rows()
    with pytest.raises(ValueError, match="dates or durations"):
        _small(False).fit(x, pd.date_range("2024", periods=len(x)))


def test_non_integer_seed_names_random_state():
    with pytest.raises(ValueError, match="random_state"):
        _small(random_state=3.).fit(*_rows())


@pytest.mark.parametrize("classifier", [False, True])
def test_weight_scale_and_roundtrip(classifier, tmp_path):
    x, y = _rows()
    if not classifier:
        y = x[:, 0]
    w = np.linspace(.3, 3, len(y))
    predict = "predict_proba" if classifier else "predict"
    a = _model(classifier, validation_fraction=.25).fit(x, y, w)
    a.save_model(tmp_path)
    scaled = [_model(classifier, validation_fraction=.25).fit(x, y, w * c)
              for c in (1e-6, 1e6)]
    for b in [type(a).load_model(tmp_path), *scaled]:
        assert b.validation_scores_ == a.validation_scores_
        assert b.weights_ == a.weights_
        np.testing.assert_array_equal(getattr(b, predict)(x), getattr(a, predict)(x))


def test_constant_weights_and_zero_rows():
    x, y = _rows()
    a = _small(xrfm="auto").fit(x, y)
    b = _small(xrfm="auto").fit(x, y, np.full(len(y), .3))
    # Counting the extra rows would also put xrfm out of reach.
    extra = np.tile(x * 1e20, (100, 1))
    w = np.repeat([.3, 0], [len(y), len(extra)])
    c = _small(xrfm="auto").fit(np.vstack([x, extra]), np.tile(y, 101), w)
    for other in (b, c):
        assert other.weights_ == a.weights_
        assert other.validation_scores_ == a.validation_scores_
        np.testing.assert_array_equal(other.predict_proba(x), a.predict_proba(x))


def test_weighted_choice_and_refits(monkeypatch):
    x, _ = _rows()
    y = x[:, 0]
    w = np.tile([1., 3.], 60)
    seen = []
    fit = lgb.LGBMRegressor.fit

    def spy(self, rows, labels, **kwargs):
        seen.append(kwargs)
        return fit(self, rows, labels, **kwargs)

    monkeypatch.setattr(lgb.LGBMRegressor, "fit", spy)
    _shares(monkeypatch, .5, .25)
    model = _model(False).fit(x[:80], y[:80], w[:80], [(x[80:], y[80:], w[80:])])
    np.testing.assert_array_equal(seen[0]["sample_weight"], w[:80] / 2)
    np.testing.assert_array_equal(seen[0]["eval_sample_weight"][0], w[80:] / 2)
    np.testing.assert_array_equal(seen[1]["sample_weight"], w / 2)
    for name in ("network", "network_refit", "xrfm_refit"):
        assert model.models_[name].used_sample_weight_
    pred = model.models_["network"].predict(x[80:])
    loss = mean_squared_error(y[80:], pred, sample_weight=w[80:])
    assert model.validation_scores_["network"] == pytest.approx(np.sqrt(loss))


def test_distinct_constants_reach_refit(monkeypatch):
    x, y = _rows()
    _shares(monkeypatch, 1)
    model = _small().fit(x[:80], y[:80], np.full(80, 2), [(x[80:], y[80:], np.full(40, 6))])
    n = model.models_["trees_refit"].num_trees()
    tree = lgb.LGBMClassifier(**dict(TREES, n_estimators=n, learning_rate=.05, num_leaves=63,
                                    colsample_bytree=.8, subsample=.8, subsample_freq=1,
                                    n_jobs=1, verbose=-1, random_state=7))
    tree.fit(x, y, sample_weight=np.repeat([1., 3.], [80, 40]))
    np.testing.assert_array_equal(model.models_["trees_refit"].predict(x, num_threads=1),
                                  tree.booster_.predict(x, num_threads=1))


def test_weights_change_shares():
    x, _ = _rows()
    u = np.tile(x[80:], (2, 1))
    v = np.r_[x[80:, 0], -x[80:, 0]]
    w = np.repeat([100, 1], 40)
    a, b = [_small(False).fit(x[:80], x[:80, 0], np.ones(80), [(u, v, weights)])
            for weights in (w, w[::-1])]
    assert a.weights_ != b.weights_


def test_zero_weight_class_keeps_its_column():
    x, y = _rows()
    y[0] = "zzz"
    model = _small().fit(x, y, np.arange(len(y)))
    np.testing.assert_array_equal(model.classes_, np.unique(y))
    assert model.predict_proba(x).shape == (len(y), 3)


def test_weighted_cross_validation():
    import inspect

    x, y = _rows()
    key = "params" if "params" in inspect.signature(cross_val_score).parameters else "fit_params"
    kw = {key: {"sample_weight": np.arange(len(y))}}
    assert np.isfinite(cross_val_score(_small(), x, y, cv=2, error_score="raise", **kw)).all()


def test_fraction_carries_validation_weights(monkeypatch):
    x, y = _rows()
    w = np.arange(1., len(y) + 1)
    net = mlp.MasaClassifier(validation_fraction=.25, random_state=7, device="cpu")
    rows = np.arange(len(x))[:, None]
    train, _, _, [(held, _)] = net._hold_out(rows, y, None)
    i, j = train[:, 0], held[:, 0]
    _shares(monkeypatch, .5, .25, .5, .25)
    a = _small(xrfm=True).fit(x, y, w)
    b = _model().fit(x[i], y[i], w[i], [(x[j], y[j], w[j])])
    assert a.validation_scores_ == b.validation_scores_
    np.testing.assert_array_equal(a.predict_proba(x), b.predict_proba(x))


def test_class_weights_stay_with_one_model():
    x, y = _rows()
    w = np.linspace(1, 2, len(x))
    scores = []
    for net, tree in [(None, None), ({"yes": 3}, None), (None, {"yes": 3})]:
        model = _small(network_params=dict(NET, class_weight=net),
                       tree_params=dict(TREES, class_weight=tree), xrfm=True)
        scores.append(model.fit(x, y, w).validation_scores_)
    base, network, trees = scores
    assert base["trees"] == network["trees"] != trees["trees"]
    assert base["network"] == trees["network"] != network["network"]
    assert base["xrfm"] == trees["xrfm"] == network["xrfm"]


def test_only_trees_find_decimal_categories_without_a_warning(monkeypatch, tmp_path):
    _fixed_shares(monkeypatch, 1)
    _, y = _rows()
    texts = np.where(y == "yes", "1.50", "2.00")
    x = pd.DataFrame({"c": list(map(Decimal, texts))})
    model = _small(network_params={**NET, "categorical_features": ["c"]}).fit(x, y)
    model.save_model(tmp_path / "mix")
    model = mlp.TreeMixClassifier.load_model(tmp_path / "mix")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*no row of column.*")
        got = model.predict_proba(x.assign(c=texts))
        np.testing.assert_array_equal(got, model.predict_proba(x))


def test_target_scale_once_before_trees(monkeypatch):
    X = np.random.default_rng(8).normal(size=(80, 3))
    y = np.arange(100, 140)
    fit = lgb.LGBMRegressor.fit

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")

        def count():
            return sum("same unit" in str(item.message) for item in seen)

        def record(*args, **kwargs):
            assert count() == 1
            return fit(*args, **kwargs)

        monkeypatch.setattr(lgb.LGBMRegressor, "fit", record)
        # Row by row: the light rows have the targets of the other table.
        w = np.tile([1, 0.01], 20)
        a, b = np.where(w == 1, y, y * 100), np.where(w == 1, y * 100, y)
        _model(False, xrfm=False).fit(X[:40], a, w, eval_set=[(X[40:], b, w)])
        assert count() == 1
        [message] = [str(item.message) for item in seen if "same unit" in str(item.message)]
        assert "value 1.18e+04, in training 120)" in message
