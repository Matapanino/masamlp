"""A column of numbers that arrives blank for a prediction, as after a join that found nothing."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import masamlp as mlp
from masamlp import MasaClassifier, MasaRegressor, TreeMixRegressor
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.generative import sample


def _table(rows=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["age", "size", "rare"])
    X["shop"] = rng.choice(["a", "b"], rows)
    return X, (3 * X["age"] + X["size"]).to_numpy()


def _said(call, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args)
    return [str(w.message) for w in caught if "tells the model nothing" in str(w.message)]


@pytest.mark.parametrize("blank", [np.nan, None, pd.NA, np.inf])
def test_a_blank_column_is_named(blank):
    X, _ = _table()
    pre = TabularPreprocessor().fit(X)
    (message,) = _said(pre.transform, X[:20].assign(age=blank))
    assert "'age'" in message and "20 rows" in message and "100%" in message


@pytest.mark.parametrize("scaler", ["quantile", "midrank", "standard", "robust", "rssc"])
@pytest.mark.parametrize("missing", ["impute", "indicator"])
def test_every_way_to_read_numbers(scaler, missing):
    X, _ = _table()
    pre = TabularPreprocessor(numeric_scaler=scaler, numeric_missing=missing).fit(X)
    assert len(_said(pre.transform, X.assign(size=np.nan))) == 1
    assert not _said(pre.transform, X)


def test_one_number_is_enough_and_few_rows_say_nothing():
    X, _ = _table()
    pre = TabularPreprocessor().fit(X)
    one = X.assign(age=np.nan)
    one.loc[299, "age"] = 1.0
    assert not _said(pre.transform, one)
    assert not _said(pre.transform, X[:19].assign(age=np.nan))


def test_a_column_with_many_blanks_in_fit_needs_more_rows():
    X, _ = _table(1000)
    X.loc[X.index % 10 != 0, "rare"] = np.nan  # 10% have a number
    X["never"] = np.nan
    pre = TabularPreprocessor().fit(X)
    blank = X.assign(rare=np.nan)
    assert not _said(pre.transform, blank[:100])  # .9 ** 100 is .00003
    (message,) = _said(pre.transform, blank[:200])
    assert "'rare'" in message and "10%" in message


def test_arrays_name_the_position():
    X = np.random.default_rng(0).normal(size=(100, 3))
    pre = TabularPreprocessor().fit(X)
    X[:, 1] = np.nan
    (message,) = _said(pre.transform, X)
    assert "'1'" in message


def test_models_say_it_once_and_after_loading(tmp_path):
    X, y = _table()
    model = MasaRegressor(n_epochs=2, n_ens=2, device="cpu", random_state=0).fit(X, y)
    blank = X.assign(age=np.nan)
    assert len(_said(model.predict, blank)) == 1
    assert len(_said(pickle.loads(pickle.dumps(model)).predict, blank)) == 1
    model.save_model(tmp_path / "m")
    loaded = MasaRegressor.load_model(tmp_path / "m")
    assert len(_said(loaded.predict, blank)) == 1
    assert not _said(loaded.predict, X)
    del model.preprocessor_.blank_share_  # a pickle of an older version
    assert not _said(model.predict, blank)


def test_the_generative_model(tmp_path):
    X, y = _table()
    model = MasaClassifier(model="gpt", n_epochs=2, device="cpu", random_state=0).fit(X, y > 0)
    blank = X.assign(age=np.nan)
    assert len(_said(model.predict, blank)) == 1
    model.save_model(tmp_path / "m")
    assert len(_said(MasaClassifier.load_model(tmp_path / "m").predict, blank)) == 1
    # These columns are for the model to draw.
    assert not _said(lambda: sample(model, 50, given=X[["size"]][:50], random_state=0))
    assert not _said(lambda: sample(model, 50, given=blank[:50], random_state=0))


def test_validation_rows_count_too():
    X, y = _table()
    model = MasaRegressor(n_epochs=2, device="cpu", random_state=0)
    valid = [(X[200:].assign(age=np.nan), y[200:])]
    assert len(_said(lambda: model.fit(X[:200], y[:200], eval_set=valid))) == 1


@pytest.mark.parametrize("share", [0, 0.5, 1])
def test_the_mixture_with_trees(monkeypatch, tmp_path, share):
    pytest.importorskip("lightgbm")
    monkeypatch.setattr(mlp.treemix, "_share", lambda *args: share)
    X, y = _table()
    model = TreeMixRegressor(
        network_params={"n_epochs": 16}, tree_params={"n_estimators": 5}, xrfm=False,
        validation_fraction=0.25, device="cpu", random_state=0,
    ).fit(X, y)
    assert ("network" in model.models_, "trees" in model.models_) == (share < 1, share > 0)
    blank = X.assign(age=np.nan)
    assert len(_said(model.predict, blank)) == 1
    assert not _said(model.predict, X)
    model.save_model(tmp_path / "m")
    assert len(_said(TreeMixRegressor.load_model(tmp_path / "m").predict, blank)) == 1


def test_infinite_values_are_not_called_blank():
    X = np.random.default_rng(0).normal(size=(100, 2))
    model = MasaRegressor(model="realmlp", n_epochs=0, device="cpu").fit(X, X[:, 0])
    with pytest.warns(UserWarning, match="has no finite number in any of its 30 rows"):
        model.predict(np.column_stack([np.r_[np.full(29, np.nan), np.inf], X[:30, 1]]))
