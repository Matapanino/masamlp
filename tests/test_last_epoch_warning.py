"""A fit that keeps its last epoch says so where valid_0 shows that an earlier one was better."""

import warnings

import numpy as np
import pytest

from masamlp import MasaClassifier, MasaRegressor, MasaSurvival, cross_fit, make_metric

SMALL = dict(model_params={"d": 32, "n_blocks": 1}, device="cpu", random_state=0)


@pytest.fixture(scope="module")
def noise():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(160, 6))
    y = rng.integers(0, 2, 160)  # nothing to learn: the loss on other rows only rises
    return X[:80], y[:80], X[80:], y[80:]


def said(fit):
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        fit()
    return [str(w.message) for w in given if "restore_best=True" in str(w.message)]


def test_an_overfitted_last_epoch_is_named_with_both_scores(noise):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=60, learning_rate=0.03, **SMALL)
    (text,) = said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))
    history = model.evals_result_["valid_0"]["logloss"]
    assert history[-1] > 1.05 * min(history)
    assert f"{min(history):.4g}" in text and f"{history[-1]:.4g}" in text and "logloss" in text


@pytest.mark.parametrize("option", [{"restore_best": True}, {"early_stopping_rounds": 60}])
def test_nothing_is_said_if_the_best_epoch_is_kept(noise, option):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=60, learning_rate=0.03, **option, **SMALL)
    assert not said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))


@pytest.mark.parametrize("scores, warned", [
    ([0.5, 0.9, 0.80], True), ([0.5, 0.9, 0.88], False), ([0.9, 0.5, 0.95], False),
    ([np.nan, 0.9, 0.80], True), ([np.nan] * 3, False), ([-0.9, -0.5, -0.55], True),
])
def test_the_direction_of_the_metric_counts_and_five_percent_are_allowed(noise, scores, warned):
    X, y, Xv, yv = noise
    left = iter(scores)
    metric = make_metric(lambda y, p: next(left), minimize=False, name="mine")
    model = MasaClassifier(n_epochs=3, eval_metric=metric, **SMALL)
    assert len(said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))) == warned


def test_only_the_first_metric_and_the_first_eval_set_count(noise):
    X, y, Xv, yv = noise
    good, bad = iter([3.0, 2.0, 1.0] * 2), iter([1.0, 2.0, 3.0] * 2)
    metrics = [make_metric(lambda y, p: next(good), minimize=True, name="good"),
               make_metric(lambda y, p: next(bad), minimize=True, name="bad")]
    model = MasaClassifier(n_epochs=3, eval_metric=metrics, **SMALL)
    assert not said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))


def test_once_for_an_ensemble_and_once_for_all_folds(noise):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=60, learning_rate=0.03, n_ens=2, **SMALL)
    assert len(said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))) == 1
    assert len(said(lambda: cross_fit(model, X, y, cv=3))) == 1


def test_a_refit_and_a_fit_without_eval_set_say_nothing(noise):
    X, y, Xv, yv = noise
    model = MasaClassifier(n_epochs=20, learning_rate=0.03, restore_best=True, **SMALL)
    model.fit(X, y, eval_set=[(Xv, yv)])
    assert not said(lambda: model.refit(X, y))
    assert not said(lambda: MasaClassifier(n_epochs=20, **SMALL).fit(X, y))


def test_a_regression_and_a_perfect_best_score(noise):
    X, y, Xv, yv = noise
    left = iter([0.0, 0.0])
    metric = make_metric(lambda y, p: next(left), minimize=True, name="zero")
    model = MasaRegressor(n_epochs=2, eval_metric=metric, **SMALL)
    assert not said(lambda: model.fit(X, y.astype(float), eval_set=[(Xv, yv.astype(float))]))


@pytest.mark.parametrize("kind", [MasaClassifier, MasaRegressor, MasaSurvival])
def test_zero_epochs_with_eval_set(noise, kind):
    X, y, Xv, yv = noise
    if kind is MasaSurvival:
        y = np.column_stack([np.arange(len(y)) + 1, y])
        yv = np.column_stack([np.arange(len(yv)) + 1, yv])
    model = kind(n_epochs=0, **SMALL)
    assert not said(lambda: model.fit(X, y, eval_set=[(Xv, yv)]))
    assert np.isfinite(model.predict(Xv)).all()


@pytest.mark.parametrize("kind", [MasaClassifier, MasaRegressor, MasaSurvival])
def test_few_rows_warning_names_snapshots(noise, kind):
    X, y, Xv, yv = noise
    if kind is MasaSurvival:
        y = np.column_stack([np.arange(len(y)) + 1, y])
        yv = np.column_stack([np.arange(len(yv)) + 1, yv])
    with pytest.warns(UserWarning, match="too few to choose.*snapshots"):
        kind(n_epochs=2, snapshots=[1, 2], **SMALL).fit(X, y, eval_set=[(Xv[:5], yv[:5])])
