"""WP5: explicit training-local knots, routing, coordinates and persistence."""
import copy
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.models.base import compute_quantile_bins


def data():
    rng = np.random.default_rng(4)
    x = pd.DataFrame({"b": rng.uniform(10, 30, 96), "cat": ["a", "b"] * 48,
                      "a": rng.uniform(-3, 3, 96), "linear": rng.normal(size=96)})
    return x, (np.arange(96) % 3 == 0).astype(int)


def estimator(**kwargs):
    return MasaClassifier(model="realmlp", model_params={"hidden_sizes": [8], "n_bins": 4},
                          num_embedding="ple", num_embedding_cols=["a", "b"],
                          cat_encoding="onehot", n_epochs=1, device="cpu", **kwargs)


@pytest.mark.parametrize("scaler", ["none", "standard", "robust", "rssc", "quantile", "midrank"])
def test_explicit_bins_coordinates_routing_and_load(scaler, tmp_path):
    x, y = data()
    bins = {"a": np.array([-2., 0., 2.]), "b": [11., 16., 20., 29.]}
    original = copy.deepcopy(bins)
    m = estimator(numeric_scaler=scaler).fit(x, y, ple_bins=bins)
    assert m.resolved_model_params_["num_embedding_idx"] == [0, 1]
    probe = x.iloc[[0] * 4].copy()
    probe["b"] = bins["b"]
    probe["a"] = [-2., 0., 2., 2.]
    expected = m.preprocessor_.transform(probe)[0]
    for actual, wanted in zip(m.resolved_model_params_["_ple_bins"],
                              [expected[:, 0], expected[:3, 1]], strict=True):
        np.testing.assert_array_equal(actual, wanted)
    for key in bins:
        np.testing.assert_array_equal(bins[key], original[key])
    m.save_model(tmp_path / "model")
    loaded = MasaClassifier.load_model(tmp_path / "model")
    assert loaded.resolved_model_params_ == m.resolved_model_params_
    np.testing.assert_array_equal(m.predict_proba(x), loaded.predict_proba(x))


def test_default_quantiles_are_unchanged():
    x, y = data()
    m = estimator().fit(x, y)
    z = m.preprocessor_.transform(x)[0][:, [0, 1]]
    expected = compute_quantile_bins(torch.from_numpy(z), 4)
    for a, b in zip(m.resolved_model_params_["_ple_bins"], expected, strict=True):
        np.testing.assert_array_equal(a, b.numpy())
    n = estimator().fit(x, y, ple_bins=None)
    np.testing.assert_array_equal(m.predict_proba(x), n.predict_proba(x))


def test_eval_labels_cannot_change_knots():
    x, y = data()
    bins = {"a": [-2., 0., 2.], "b": [11., 20., 29.]}
    a = estimator().fit(x, y, ple_bins=bins, eval_set=[(x, y)])
    b = estimator().fit(x, y, ple_bins=bins, eval_set=[(x, 1-y)])
    assert a.resolved_model_params_["_ple_bins"] == b.resolved_model_params_["_ple_bins"]


@pytest.mark.parametrize("bins,match", [
    ({}, "exactly"), ({"a": [-2, 0, 2]}, "exactly"),
    ({"a": [-2, 0, 2], "cat": [0, 1]}, "exactly"),
    ({"a": [-2, 0, 2], "b": [11, 20, 29], "linear": [0, 1]}, "exactly"),
    ({"a": [-2, -2, 2], "b": [11, 29]}, "increasing"),
    ({"a": [2, -2], "b": [11, 29]}, "increasing"),
    ({"a": [-2, np.nan], "b": [11, 29]}, "finite"),
    ({"a": [-2], "b": [11, 29]}, "at least two"),
    ({"a": [[-2, 2]], "b": [11, 29]}, "1-D"),
    ([-2, 0, 2], "mapping"),
])
def test_reject_invalid_bins(bins, match):
    x, y = data()
    with pytest.raises(ValueError, match=match):
        estimator().fit(x, y, ple_bins=bins)


def test_reject_transformed_collisions():
    x, y = data()
    with pytest.raises(ValueError, match="transformed"):
        estimator(numeric_scaler="quantile").fit(
            x, y, ple_bins={"a": [-100, -99, 0, 2], "b": [11, 29]})


def test_requires_ple():
    x, y = data()
    with pytest.raises(ValueError, match="num_embedding='ple'"):
        MasaClassifier(n_epochs=1).fit(x, y, ple_bins={"a": [-2, 2]})


def test_unnamed_array_regression_and_refit(tmp_path):
    from masamlp import MasaRegressor

    x = np.arange(120, dtype=float).reshape(60, 2)
    y = np.sin(x[:, 0])
    bins = {"1": [1., 11., 119.], "0": [0., 20., 118.]}
    m = MasaRegressor(model="realmlp", model_params={"hidden_sizes": [8], "n_bins": 3},
                      num_embedding="ple", numeric_scaler="standard", n_epochs=1,
                      device="cpu").fit(x, y, ple_bins=bins)
    saved = copy.deepcopy(m.resolved_model_params_["_ple_bins"])
    m.save_model(tmp_path / "regressor")
    loaded = MasaRegressor.load_model(tmp_path / "regressor")
    np.testing.assert_array_equal(m.predict(x), loaded.predict(x))
    loaded.best_iterations_ = [0]
    with pytest.warns(UserWarning, match="fitted with ple_bins, which refit does not repeat"):
        loaded.refit(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = loaded.refit(x, y, ple_bins=bins)
    assert same.resolved_model_params_["_ple_bins"] == saved
    loaded.fit(x, y)
    assert loaded.resolved_model_params_["_ple_bins"] != saved


def test_automatic_onehot_bypass_with_explicit_bins():
    x, y = data()
    bins = {"b": [11, 29], "a": [-2, 2], "linear": [-1, 1]}
    m = MasaClassifier(model="realmlp", model_params={"hidden_sizes": [8]},
                       num_embedding="ple", cat_encoding="onehot", n_epochs=1,
                       device="cpu").fit(x, y, ple_bins=bins)
    assert m.resolved_model_params_["num_embedding_idx"] == [0, 1, 2]
    assert len(m.resolved_model_params_["_ple_bins"]) == 3


def test_duplicate_input_names_are_ambiguous():
    x, y = data()
    x.columns = ["a", "cat", "a", "linear"]
    with pytest.raises(ValueError, match="unique input column names"):
        MasaClassifier(model="realmlp", num_embedding="ple", n_epochs=1,
                       device="cpu").fit(x, y, ple_bins={"a": [-2, 2], "linear": [-1, 1]})
