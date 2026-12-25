"""cross_fit with MasaSurvival: scores that mean something, folds with events, curves."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from masamlp import CompetingRisks, MasaClassifier, MasaRegressor, MasaSurvival, cross_fit

KW = dict(
    model="realmlp", n_epochs=4, batch_size=64, device="cpu", random_state=3, restore_best=True
)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 3))
    time, end = rng.exponential(np.exp(-X[:, 0])), rng.exponential(2, 240)
    return X, np.column_stack([np.minimum(time, end), time <= end]).astype(float)


@pytest.fixture
def no_fit(monkeypatch):
    def fit(*args, **kwargs):
        raise AssertionError("a fit has begun")

    monkeypatch.setattr(MasaSurvival, "fit", fit)


def far_off(y, hazard):
    """A metric of one's own: it gets the cumulative hazard at ``times_``, or log ratios."""
    return float(np.mean(np.abs(y[:, 1] - hazard.reshape(len(y), -1)[:, 0])))


@pytest.mark.parametrize("objective", ["hazard", "cox"])
@pytest.mark.parametrize("metric", [None, "c_index", "ibs", far_off])
def test_the_scores_are_those_of_the_fits(table, objective, metric):
    if objective == "cox" and metric == "ibs":
        metric = ["c_index", "survival_nll"]
    fitted = cross_fit(MasaSurvival(objective=objective, **KW, eval_metric=metric), *table, cv=3)
    for est, score in zip(fitted.estimators_, fitted.fold_scores_, strict=True):
        name, history = next(iter(est.evals_result_["valid_0"].items()))
        if name == "survival_nll" and objective == "cox":  # the partial likelihood: no baseline
            assert score != pytest.approx(history[est.best_iteration_], rel=0.1)
        else:
            assert score == pytest.approx(history[est.best_iteration_], rel=1e-4)
    held = [len(rows) for _, rows in fitted.splits_]
    assert fitted.oof_score_ == pytest.approx(np.average(fitted.fold_scores_, weights=held))


def test_the_curves_of_one_model_are_not_scored_by_the_risk_of_another(table):
    """All five folds together would need curves at the same times."""
    X, y = table
    fitted = cross_fit(MasaSurvival(**KW), X, y, cv=3)
    for (_, held), est in zip(fitted.splits_, fitted.estimators_, strict=True):
        np.testing.assert_array_equal(fitted.oof_prediction_[held], est.predict(X[held]))
    assert fitted.oof_prediction_.shape == (240,)


@pytest.mark.parametrize("form", ["tuple", "frame", "structured"])
def test_every_form_of_the_target(table, form):
    X, y = table
    given = {
        "tuple": (y[:, 0], y[:, 1]),
        "frame": pd.DataFrame(y, columns=["time", "event"]),
        "structured": np.array(
            [(e > 0, t) for t, e in y], dtype=[("event", bool), ("time", float)]
        ),
    }[form]
    ones, others = (cross_fit(MasaSurvival(**KW), X, target, cv=3) for target in (y, given))
    np.testing.assert_array_equal(ones.oof_prediction_, others.oof_prediction_)
    assert ones.oof_score_ == others.oof_score_


def test_rows_that_enter_late(table):
    X, y = table
    start = y[:, 0] * np.random.default_rng(1).uniform(0, 0.5, len(y))
    given = np.column_stack([start, y])
    fitted = cross_fit(MasaSurvival(**KW), X, given, cv=KFold(3))
    for i, (train, held) in enumerate(KFold(3).split(X)):
        one = MasaSurvival(**{**KW, "random_state": 3 + i})
        one.fit(X[train], given[train], eval_set=[(X[held], given[held])])
        np.testing.assert_array_equal(fitted.oof_prediction_[held], one.predict(X[held]))
        assert fitted.fold_scores_[i] == one.evaluate(X[held], given[held])


def test_every_fold_has_its_share_of_the_events(table):
    X, y = table
    y[:, 1] = np.arange(len(y)) % 12 == 0  # 20 events
    fitted = cross_fit(MasaSurvival(**KW), X, y, cv=5)
    assert [y[held, 1].sum() for _, held in fitted.splits_] == [4] * 5
    again = cross_fit(MasaSurvival(**KW), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    for one, other in zip(fitted.splits_, again.splits_, strict=True):
        np.testing.assert_array_equal(one[1], other[1])


def test_groups_of_stretches(table):
    X, y = table
    subject = np.arange(len(y)) // 2
    fitted = cross_fit(MasaSurvival(**KW), X, y, groups=subject, cv=3)
    for train, held in fitted.splits_:
        assert not set(subject[train]) & set(subject[held])


def test_stretches_of_the_same_subjects_need_groups(table):
    X, y = table
    n = len(y) // 2
    half = y[:n, 0] / 2  # every subject has two rows: until its half time, and from there on
    y = np.column_stack(
        [np.r_[np.zeros(n), half], np.r_[half, y[:n, 0]], np.r_[np.zeros(n), y[:n, 1]]]
    )
    subject = np.tile(np.arange(n), 2)
    with pytest.warns(UserWarning, match="100% of the rows that enter late.*groups"):
        cross_fit(MasaSurvival(**KW), X, y, cv=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cross_fit(MasaSurvival(**KW), X, y, groups=subject, cv=3)
        cross_fit(MasaSurvival(**KW), X, y, cv=list(GroupKFold(3).split(X, y, subject)))


def test_a_fold_without_events_is_found_before_the_first_fit(table, no_fit):
    X, y = table
    splits = list(KFold(3).split(X))
    y[splits[2][1], 1] = 0
    with pytest.raises(ValueError, match="fold 2"):
        cross_fit(MasaSurvival(**KW, eval_metric="c_index"), X, y, cv=splits)
    y[:, 1] = 0
    y[splits[0][1], 1] = 1
    with pytest.raises(ValueError, match="fold 0.*no event among the training rows"):
        cross_fit(MasaSurvival(**KW, eval_metric="c_index"), X, y, cv=splits)


def test_rows_of_weight_0_are_not_scored(table):
    X, y = table
    weight = np.ones(len(y))
    weight[::4] = 0
    fitted = cross_fit(MasaSurvival(**KW), X, y, sample_weight=weight, cv=3)
    counted = [held[weight[held] > 0] for _, held in fitted.splits_]
    for rows, est, score in zip(counted, fitted.estimators_, fitted.fold_scores_, strict=True):
        assert score == est.evaluate(X[rows], y[rows])
    assert not np.isnan(fitted.oof_prediction_).any()
    assert fitted.oof_score_ == pytest.approx(
        np.average(fitted.fold_scores_, weights=[len(rows) for rows in counted])
    )


def test_what_the_estimator_that_held_a_row_out_says_of_it(table):
    X, y = table
    fitted = cross_fit(MasaSurvival(**KW), X, y, cv=3)
    times = [0.2, 0.5, 1.0]
    curves = fitted.out_of_fold(lambda est, rows: est.predict_survival_function(X[rows], times))
    assert curves.shape == (len(y), 3)
    for (_, held), est in zip(fitted.splits_, fitted.estimators_, strict=True):
        np.testing.assert_array_equal(curves[held], est.predict_survival_function(X[held], times))
    risk = fitted.out_of_fold(lambda est, rows: est.predict(X[rows]))
    np.testing.assert_array_equal(risk, fitted.oof_prediction_)


def test_out_of_fold_with_rows_of_several_folds_and_of_none(table):
    X, y = table
    splits = [(np.arange(100, 200), np.arange(50)), (np.arange(100, 200), np.arange(25, 75))]
    est = MasaRegressor(**KW)
    fitted = cross_fit(est, X, X[:, 0], cv=splits)
    got = fitted.out_of_fold(lambda est, rows: est.predict(X[rows]))
    np.testing.assert_array_equal(got, fitted.oof_prediction_)
    one, other = (e.predict(X[25:50]) for e in fitted.estimators_)
    np.testing.assert_allclose(got[25:50], (one + other) / 2, rtol=1e-5)
    assert np.isnan(got[75:]).all() and not np.isnan(got[:75]).any()
    with pytest.raises(ValueError, match="50 rows"):
        fitted.out_of_fold(lambda est, rows: est.predict(X))
    names = cross_fit(MasaClassifier(**KW), X, X[:, 0] > 0, cv=3)
    chances = names.out_of_fold(lambda est, rows: est.predict_proba(X[rows]))
    np.testing.assert_array_equal(chances, names.oof_prediction_)


def test_competing_risks_are_fitted_fold_by_fold(table):
    X, y = table
    with pytest.raises(TypeError, match="one fold after the other"):
        cross_fit(CompetingRisks(MasaSurvival(**KW), causes=[1]), X, y)


def test_a_model_to_start_from(table):
    X, y = table
    first = MasaSurvival(**KW).fit(X[:120], y[:120], eval_set=[(X[120:], y[120:])])
    fitted = cross_fit(clone(first), X, y, cv=3, init_model=first)
    assert np.isfinite(fitted.fold_scores_).all()
    assert all(est.used_init_model_ for est in fitted.estimators_)


def test_it_goes_on_where_it_was_interrupted(table, tmp_path):
    ones, others = (
        cross_fit(MasaSurvival(**KW), *table, cv=3, checkpoint_dir=tmp_path) for _ in range(2)
    )
    np.testing.assert_array_equal(ones.oof_prediction_, others.oof_prediction_)
    assert ones.oof_score_ == others.oof_score_
