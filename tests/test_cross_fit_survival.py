"""cross_fit with MasaSurvival: scores that mean something, folds with events, curves."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

from masamlp import CompetingRisks, MasaClassifier, MasaRegressor, MasaSurvival, cross_fit
from masamlp.core.survival import IntegratedBrier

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
    """A metric of one's own: it gets the cumulative hazard where the intervals end, or log
    ratios."""
    return float(np.mean(np.abs(y[:, 1] - hazard.reshape(len(y), -1)[:, 0])))


@pytest.mark.parametrize("objective", ["hazard", "cox"])
@pytest.mark.parametrize("metric", [None, "c_index", "ibs", far_off])
def test_the_scores_are_those_of_the_fits(table, objective, metric):
    if objective == "cox" and metric == "ibs":
        metric = ["c_index", "survival_nll"]
    X, y = table
    fitted = cross_fit(MasaSurvival(objective=objective, **KW, eval_metric=metric), X, y, cv=3)
    for est, score, (_, held) in zip(
        fitted.estimators_, fitted.fold_scores_, fitted.splits_, strict=True
    ):
        name, history = next(iter(est.evals_result_["valid_0"].items()))
        if name in ("ibs", "c_index") and objective == "hazard":
            assert score == est.evaluate(X[held], y[held], name)  # at the common times
            cuts = est._curve.cuts
            if name == "ibs":
                own = est.evaluate(X[held], y[held], name, times=cuts)
                assert own == pytest.approx(history[est.best_iteration_], rel=1e-4)
        elif name == "survival_nll" and objective == "cox":  # the partial likelihood: no baseline
            assert score != pytest.approx(history[est.best_iteration_], rel=0.1)
        else:
            assert score == pytest.approx(history[est.best_iteration_], rel=1e-4)
    held = [len(rows) for _, rows in fitted.splits_]
    assert fitted.oof_score_ == pytest.approx(np.average(fitted.fold_scores_, weights=held))


def test_all_folds_and_settings_answer_at_the_same_times(table):
    """Otherwise the risk of a row, or its Brier score, depends on the fold that held it out."""
    X, y = table
    X = X * 1e-9  # nothing to learn: all rows are alike
    ones = cross_fit(MasaSurvival(**KW, eval_metric="ibs"), X, y, cv=3)
    weight = np.random.default_rng(0).uniform(0.1, 9, len(y))
    other = MasaSurvival(**KW, objective="cox", n_intervals=9)
    others = cross_fit(other, X, y, sample_weight=weight, cv=3)
    times = ones.estimators_[0].times_
    assert len({len(est._curve.cuts) for est in (*ones.estimators_, *others.estimators_)}) > 1
    for est in (*ones.estimators_, *others.estimators_):
        np.testing.assert_array_equal(est.times_, times)
    curves = ones.out_of_fold(lambda est, rows: est.predict_survival_function(X[rows]))
    np.testing.assert_allclose(1 - curves.mean(axis=1), ones.oof_prediction_, rtol=1e-6)


@pytest.mark.parametrize("objective", ["hazard", "cox"])
def test_copies_of_a_fold_give_risks_on_the_same_scale(table, objective, tmp_path):
    """A limit that suits the out-of-fold risks has to suit the final model."""
    X, y = table
    X = X * 1e-9
    fitted = cross_fit(MasaSurvival(**KW, objective=objective, n_intervals=3), X, y, cv=3)
    est, level = fitted.estimators_[0], np.median(fitted.oof_prediction_)
    est.save_model(tmp_path / "m")
    loaded = MasaSurvival.load_model(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict(X), est.predict(X))
    rows = fitted.splits_[0][0]
    for more in (
        est.refit(X, y),
        loaded.refit(X, y),
        clone(est).fit(X[rows], y[rows], eval_set=[(X, y)]),
        pickle.loads(pickle.dumps(est)),
    ):
        assert list(more.times_) == list(est.times_)
        assert np.median(more.predict(X)) == pytest.approx(level, rel=0.1)
    assert np.median(clone(est).set_params(times=None).fit(X, y, eval_set=[(X, y)]).predict(X)) > (
        1.1 * level
    )


def test_every_fold_knows_the_common_times(table):
    """One hospital watched its patients for one year, the other for five."""
    rng = np.random.default_rng(1)
    place = np.arange(400) % 2
    time, end = rng.exponential(5, 400), np.where(place, 5.0, 1.0)
    y = np.column_stack([np.minimum(time, end), time <= end])
    est = MasaSurvival(**{**KW, "n_epochs": 1}, eval_metric="ibs")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nor does a time that nobody asked for warn
        fitted = cross_fit(est, rng.normal(size=(400, 2)), y, groups=place, cv=2)
        for one in fitted.estimators_:
            one.predict_survival_function(rng.normal(size=(5, 2)))
    assert fitted.estimators_[0].times_[-1] <= 1.0
    X, y = table
    for cv in (KFold(3), KFold(3, shuffle=True, random_state=0)):
        fitted = cross_fit(MasaSurvival(**KW, eval_metric="ibs"), X, y, cv=cv)
        for one, (_, held) in zip(fitted.estimators_, fitted.splits_, strict=True):
            assert one.n_at_risk().min() >= 10
            assert IntegratedBrier(one.times_).reached(y[held]).all()


def test_times_of_ones_own(table):
    X, y = table
    fitted = cross_fit(MasaSurvival(**KW, times=[0.5]), X, y, cv=3)
    chance = fitted.out_of_fold(lambda est, rows: est.predict_survival_function(X[rows], [0.5]))
    np.testing.assert_allclose(fitted.oof_prediction_, 1 - chance[:, 0], rtol=1e-6)


def test_a_start_from_a_fold_has_the_intervals_of_its_network(table):
    X, y = table
    est = cross_fit(MasaSurvival(**KW, n_intervals=3), X, y, cv=3).estimators_[0]
    more = MasaSurvival(**KW).fit(X, y, eval_set=[(X, y)], init_model=est)
    np.testing.assert_array_equal(more.times_[:-1], est._curve.cuts[:-1])


def test_the_curves_of_one_model_are_not_scored_by_the_risk_of_another(table):
    """Each has its own curve of the training rows."""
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
        curves = one.predict_survival_function(X[held], fitted.estimators_[i].times_)
        np.testing.assert_allclose(fitted.oof_prediction_[held], 1 - curves.mean(axis=1), 1e-9)
        assert fitted.fold_scores_[i] == one.evaluate(X[held], given[held])


def test_times_at_which_few_rows_were_watched_are_named_once_for_all_folds(table):
    X, y = table
    given = np.column_stack([np.full(len(y), 0.2), y[:, 0] + 0.2, y[:, 1]])
    said = r"^fold 0: fewer than 10 .* from 0 to 0\.2: .* \(3 of 3 folds have such times\)$"
    with pytest.warns(UserWarning, match=said) as warned:
        cross_fit(MasaSurvival(**{**KW, "n_epochs": 1}), X, given, cv=3)
    assert [w.filename for w in warned] == [__file__]


@pytest.mark.parametrize("metric", ["ibs", far_off])
def test_only_training_rows_enter_late(table, metric):
    """The rows of such a fold have two columns then, as for a fit."""
    X, y = table
    given = np.column_stack([np.zeros(len(y)), y])
    given[:80, 0] = y[:80, 0] / 2
    est = MasaSurvival(**{**KW, "random_state": 3}, eval_metric=metric)
    train, held = np.arange(160), np.arange(160, 240)
    fitted = cross_fit(est, X, given, cv=[(train, held)])
    est.fit(X[train], given[train], eval_set=[(X[held], given[held])])
    assert fitted.estimators_[0].best_iteration_ == est.best_iteration_


def test_every_fold_has_its_share_of_the_events(table):
    X, y = table
    y[:, 1] = np.arange(len(y)) % 12 == 0  # 20 events
    with pytest.warns(UserWarning, match=r"fold 0 validates on only 4 events.*\(5 of 5.*each fold"
                      ) as given:
        fitted = cross_fit(MasaSurvival(**KW), X, y, cv=5)
    assert len(given) == 1  # not once more for every fit
    assert [y[held, 1].sum() for _, held in fitted.splits_] == [4] * 5
    est = MasaSurvival(**{**KW, "restore_best": False})
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no epoch is chosen
        again = cross_fit(est, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    for one, other in zip(fitted.splits_, again.splits_, strict=True):
        np.testing.assert_array_equal(one[1], other[1])


def test_events_after_the_last_one_of_the_training_rows_name_the_fold(table):
    X, y = table
    X, y = X[(order := np.argsort(y[:, 0]))], y[order]
    events = np.flatnonzero(y[:, 1])
    for late in (2, 3):  # with few events, one or two of them happen to be the last
        held = np.r_[np.arange(0, events[-late], 10), events[-late]:240]
        folds = [(np.setdiff1d(np.arange(240), held), held)]
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            cross_fit(MasaSurvival(**{**KW, "restore_best": False}), X, y, cv=folds)
        said = [str(w.message) for w in given if "came after" in str(w.message)]
        assert len(said) == (late == 3)
    assert said[0].startswith(f"fold 0: 3 of the {int(y[held, 1].sum())} events came after")


def test_groups_of_stretches(table):
    X, y = table
    subject = np.arange(len(y)) // 2
    fitted = cross_fit(MasaSurvival(**KW), X, y, groups=subject, cv=3)
    for train, held in fitted.splits_:
        assert not set(subject[train]) & set(subject[held])


@pytest.mark.parametrize("gap, day", [(0, 1), (1, 1), (0, 1 / 365.25)])
def test_stretches_of_the_same_subjects_need_groups(gap, day):
    """Every subject has three rows. The days are whole numbers."""
    rng = np.random.default_rng(0)
    ends = np.cumsum(rng.integers(5, 120, (80, 3)), axis=1)
    start = np.column_stack([np.zeros(80), ends[:, :2] + gap])
    event = np.column_stack([np.zeros((80, 2)), rng.random(80) < 0.6])
    y = np.stack([start * day, ends * day, event], axis=2).reshape(-1, 3)
    subject, X = np.repeat(np.arange(80), 3), rng.normal(size=(240, 2))
    est = MasaSurvival(**{**KW, "n_epochs": 1})
    for cv in (3, KFold(3, shuffle=True, random_state=0)):
        with pytest.warns(UserWarning, match="100% of the rows that enter late.*as groups"):
            cross_fit(est, X, y, cv=cv)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cross_fit(est, X, y, groups=subject, cv=3)
        cross_fit(est, X, y, cv=list(GroupKFold(3).split(X, y, subject)))
    with pytest.warns(UserWarning, match="100% of the rows that enter late.*give an eval_set"):
        est.set_params(validation_fraction=0.3).fit(X, y)


@pytest.mark.parametrize("day", [1, 1 / 365.25])
def test_subjects_who_enter_late_on_the_days_on_which_others_leave(day, no_fit):
    """By chance most of them find a row that ends when they begin."""
    rng = np.random.default_rng(0)
    start = np.where(np.arange(1500) % 2, rng.integers(1, 365, 1500), 0)
    time = start + 1 + rng.integers(0, 200, 1500)
    y = np.column_stack([start * day, np.minimum(time, 366) * day, rng.random(1500) < 0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(AssertionError, match="a fit has begun"):
            cross_fit(MasaSurvival(**KW), np.zeros((1500, 1)), y, cv=3)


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
    y[:, 1] = 0
    with pytest.raises(ValueError, match="no event"):
        cross_fit(MasaSurvival(**KW), X, y, cv=3)


def test_the_events_of_one_group_count_once(table):
    """Each of 15 machines has a row per day, and the days until it failed or was last seen."""
    machine = np.repeat(np.arange(15), 10)
    time = np.tile(np.arange(10.0, 0, -1), 15) + machine / 100
    for failed, few in ((12, None), (3, "only 3 events, where those of a group count once")):
        est = MasaSurvival(**{**KW, "restore_best": True})
        y = np.stack([time, machine < failed], axis=1)
        assert est._too_few(y) is None
        said = est._too_few(y, machine)
        assert said is None if few is None else said.startswith(few)
    y[machine == 0, 1] = np.arange(10) % 2  # rows that differ count
    assert est._too_few(y, machine).startswith("only 7 events")
    assert est._too_few(np.stack([time, time * 0], axis=1), machine).startswith("no event:")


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
