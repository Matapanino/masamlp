"""``MasaRegressor(objective="quantile", objective_params={"alpha": 0.9})``."""

import json
import warnings

import numpy as np
import pytest
from sklearn.base import clone

from masamlp import Huber, MasaRegressor, Quantile, RealPackRegressor

_KW = dict(n_epochs=30, learning_rate=0.01, device="cpu", random_state=0,
           model_params={"d": 16, "n_blocks": 1})


@pytest.mark.parametrize(
    ("name", "params", "instance"),
    [("quantile", {"alpha": 0.9}, Quantile(0.9)), ("huber", {"delta": 0.2}, Huber(0.2))],
)
def test_params_act_like_an_instance_and_survive(tmp_path, reg_data, name, params, instance):
    X, y, X_val, y_val = reg_data
    fit = dict(eval_set=[(X_val, y_val)])
    m = MasaRegressor(objective=name, objective_params=params, restore_best=True, **_KW)
    want = MasaRegressor(objective=instance, restore_best=True, **_KW).fit(X, y, **fit)
    default = MasaRegressor(objective=name, restore_best=True, **_KW).fit(X, y, **fit)
    m.fit(X, y, **fit)
    np.testing.assert_array_equal(m.predict(X_val), want.predict(X_val))
    assert not np.array_equal(m.predict(X_val), default.predict(X_val))
    np.testing.assert_array_equal(clone(m).fit(X, y, **fit).predict(X_val), m.predict(X_val))

    refitted = m.refit(X, y).predict(X_val)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is dropped
        m.save_model(tmp_path)
        loaded = MasaRegressor.load_model(tmp_path)
        np.testing.assert_array_equal(loaded.refit(X, y).predict(X_val), refitted)
    assert loaded.objective_params == params == json.loads(
        (tmp_path / "manifest.json").read_text())["params"]["objective_params"]


def test_alpha_decides_how_many_targets_lie_below_the_prediction(reg_data):
    X, y, _, _ = reg_data
    low, high = (
        MasaRegressor(objective="quantile", objective_params={"alpha": alpha}, **_KW).fit(X, y)
        for alpha in (0.1, 0.9)
    )
    assert np.mean(y <= low.predict(X)) < 0.3 and np.mean(y <= high.predict(X)) > 0.7


@pytest.mark.parametrize(
    ("objective", "params", "message"),
    [
        ("quantile", {"beta": 1.0}, r"'quantile'.*\['beta'\].*\['alpha'\]"),
        ("huber", {"alpha": 0.9, "delta": 1.0}, r"'huber'.*\['alpha'\].*\['delta'\]"),
        (None, {"alpha": 0.9}, r"'squared_error'.*\['alpha'\].*\[\]"),
        ("quantile", {"alpha": 2.0}, "alpha must be in"),
        (Quantile(0.9), {"alpha": 0.5}, "given by its name"),
        (lambda y, raw: (raw - y).abs().mean(dim=1), {"alpha": 0.5}, "given by its name"),
    ],
)
def test_params_that_do_not_apply_raise(reg_data, objective, params, message):
    X, y, _, _ = reg_data
    with pytest.raises(ValueError, match=message):
        MasaRegressor(objective=objective, objective_params=params, **_KW).fit(X, y)


@pytest.mark.parametrize("objective", ["quantile", Quantile(0.9)])
def test_a_quantile_fit_is_scored_by_its_own_loss(reg_data, objective):
    """The root mean square error is best for a prediction of the mean."""
    X, y, X_val, y_val = reg_data
    params = {"alpha": 0.9} if objective == "quantile" else None
    est = MasaRegressor(objective=objective, objective_params=params, restore_best=True, **_KW)
    est.fit(X, y, eval_set=[(X_val, y_val)])
    scores = est.evals_result_["valid_0"]["pinball"]
    error = y_val - est.predict(X_val)
    assert np.maximum(0.9 * error, -0.1 * error).mean() == pytest.approx(min(scores), rel=1e-5)
    rates = {"learning_rate": [0.01, 0.02]}
    pack = RealPackRegressor(est, n_members=2, top_k=1, search_space=rates)
    pack.fit(X, y, eval_set=(X_val, y_val))
    assert list(pack.estimator_.evals_result_["valid_0"]) == ["pinball"]
    named = clone(est).set_params(eval_metric="rmse").fit(X, y, eval_set=[(X_val, y_val)])
    assert list(named.evals_result_["valid_0"]) == ["rmse"]
