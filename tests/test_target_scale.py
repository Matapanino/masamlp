"""Only the first, user-supplied validation target is compared to training."""

import warnings

import numpy as np
import pandas as pd
import pytest

from masamlp import CompetingRisks, MasaClassifier, MasaRegressor, MasaSurvival, cross_fit

X = np.random.default_rng(42).normal(size=(100, 3))
Y = np.arange(100, 120)
SMALL = dict(n_epochs=2, model_params={"d": 8, "n_blocks": 1}, random_state=3, device="cpu")


def notices(model, a, b, w=None, v=None, extra=()):
    pair = (X[50:50 + len(b)], b)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.fit(X[:len(a)], a, w, eval_set=[pair if v is None else (*pair, v), *extra])
    return [str(item.message) for item in seen if "same unit" in str(item.message)]


@pytest.mark.parametrize("b", [100 * Y, np.log1p(Y), (Y - Y.mean()) / Y.std()])
def test_one_transform(b):
    [message] = notices(MasaRegressor(**SMALL), Y, b)
    assert "eval_set[0]" in message and "transform" in message and "110" in message
    assert f"{np.median(b):.3g}" in message


def test_only_first_and_enough_positive_rows():
    model = MasaRegressor(**SMALL)
    assert not notices(model, Y, Y[::-1], extra=[(X[70:90], Y * 100)])
    for a, b in [(Y[:-1], Y * 100), (Y, Y[:-1] * 100)]:
        assert not notices(model, a, b)
    w = np.r_[np.ones(19), 0]
    assert not notices(model, Y, Y * 100, w=w)
    assert not notices(model, Y, Y * 100, v=w)
    w = np.repeat([1, 0], 20)
    assert len(notices(model, np.r_[Y, Y * 100], np.r_[Y * 100, Y], w, w)) == 1


def test_spread_and_columns():
    x = np.arange(-10, 11)
    a = np.column_stack((x, x))
    model = MasaRegressor(**SMALL)
    assert not notices(model, a, a * 3)
    [message] = notices(model, a, np.column_stack((x, x * 100)))
    assert "column 1" in message and "-800" in message and "-8" in message
    assert len(notices(model, x * 100, x)) == 1


def test_ties_and_types():
    model = MasaRegressor(**SMALL)
    a = np.zeros((20, 1), dtype=bool)
    assert not notices(model, a, np.ones(20) * 0)
    assert not notices(model, a, np.arange(20) >= 5)
    assert len(notices(model, a, np.arange(20) >= 4)) == 1
    b = pd.Series(Y * 100, index=np.arange(20) * 3, dtype=object)
    assert len(notices(model, Y.astype("float16"), b)) == 1


def test_many_zeros_and_a_few_large_values():
    """The 90 % points of two draws of one distribution can lie far apart."""
    a, b = np.repeat([0.0, 1, 1000], [40, 6, 4]), np.repeat([0.0, 1, 1000], [16, 1, 3])
    assert np.percentile(a, 90) == 1 and np.percentile(b, 90) == 1000
    assert not notices(MasaRegressor(**SMALL), a, b)


def test_classifier_and_folds():
    assert not notices(MasaClassifier(**SMALL), np.arange(20) >= 19, np.ones(20))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        folds = [(np.arange(20), np.arange(20, 40)), (np.arange(20, 40), np.arange(20))]
        cross_fit(MasaRegressor(**SMALL), X[:40], np.r_[Y, Y * 100], cv=folds)
    assert not any("same unit" in str(item.message) for item in seen)


@pytest.mark.parametrize("competing", [False, True])
def test_observed_times(competing):
    model = MasaSurvival(**SMALL)
    event = np.tile([0, 1, 0, 2], 5)
    if competing:
        model = CompetingRisks(model, [1, 2])
    else:
        event = event > 0
    with pytest.warns(UserWarning, match="same unit") as seen:
        model.fit(X[:20], (Y, event), eval_set=[(X[20:40], (100 * Y, event))])
    assert sum("same unit" in str(item.message) for item in seen) == 1


def test_predictions_unchanged(monkeypatch):
    def predict():
        model = MasaRegressor(**SMALL, restore_best=True)
        messages = notices(model, Y, Y * 100)
        return messages, model.predict(X[70:])

    messages, before = predict()
    assert messages
    monkeypatch.setattr("masamlp.sklearn.warn_target_scale", lambda *args, **kwargs: None)
    messages, after = predict()
    assert not messages
    assert before.tobytes() == after.tobytes()
