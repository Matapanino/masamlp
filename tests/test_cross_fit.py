"""cross_fit: one fit per fold, predictions for the rows that each held out, and their mean."""

import os
import pickle
import warnings
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RepeatedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

from masamlp import (
    MasaClassifier,
    MasaRegressor,
    MasaSurvival,
    RealPackClassifier,
    cross_fit,
    crossfit,
    time_folds,
)
from masamlp.core.metrics import NonFiniteError, get_metric

KW = dict(model="realmlp", n_epochs=4, batch_size=32, device="cpu", random_state=3)


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(150, 3)), columns=list("abc"), index=np.arange(150)[::-1])
    X["kind"] = pd.Categorical(rng.choice(["u", "v", "w"], 150))
    signal = X["a"] - X["b"] + (X["kind"] == "u")
    return X, signal.to_numpy() + rng.normal(size=150) * 0.1


def three(y):
    return np.array(["low", "mid", "top"])[np.digitize(y, np.quantile(y, [0.4, 0.8]))]


def test_zero_rows(table):
    X, y = table
    with pytest.raises(ValueError, match="at least one row"):
        cross_fit(MasaRegressor(**KW), X[:0], y[:0])


def test_every_fold_is_the_fit_with_its_rows_as_eval_set(table):
    X, y = table
    est = MasaRegressor(**KW, restore_best=True, n_ens=2)
    before = est.get_params()
    fitted = cross_fit(est, X, y, cv=KFold(3))
    assert est.get_params() == before and not hasattr(est, "models_")
    by_hand = []
    for i, (train, held) in enumerate(KFold(3).split(X)):
        one = clone(est).set_params(random_state=3 + 2 * i)  # after the seeds of n_ens members
        one.fit(X.iloc[train], y[train], eval_set=[(X.iloc[held], y[held])])
        np.testing.assert_array_equal(fitted.estimators_[i].predict(X), one.predict(X))
        assert fitted.estimators_[i].evals_result_ == one.evals_result_
        np.testing.assert_array_equal(fitted.splits_[i][0], train)
        np.testing.assert_array_equal(fitted.splits_[i][1], held)
        np.testing.assert_allclose(
            fitted.oof_prediction_[held], one.predict(X.iloc[held]), rtol=1e-6
        )
        by_hand.append(one.predict(X))
    np.testing.assert_allclose(fitted.predict(X), np.mean(by_hand, axis=0), rtol=1e-6)
    rmse = np.sqrt(np.mean((fitted.oof_prediction_ - y) ** 2))
    assert fitted.oof_score_ == pytest.approx(rmse, rel=1e-6)
    assert not hasattr(fitted, "predict_proba")


@pytest.mark.parametrize("binary", [True, False])
def test_classes_and_probabilities(table, binary):
    X, y = table
    labels = np.where(y > 0.5, "yes", "no") if binary else three(y)
    fitted = cross_fit(MasaClassifier(**KW, restore_best=True), X, labels, cv=4)
    classes = np.unique(labels)
    assert fitted.classes_.tolist() == classes.tolist()
    assert fitted.oof_prediction_.shape == (150, len(classes))
    np.testing.assert_allclose(fitted.oof_prediction_.sum(axis=1), 1.0, rtol=1e-5)
    proba = np.mean([e.predict_proba(X) for e in fitted.estimators_], axis=0)
    np.testing.assert_allclose(fitted.predict_proba(X), proba, rtol=1e-6)
    np.testing.assert_array_equal(fitted.predict(X), classes[proba.argmax(axis=1)])
    codes = np.searchsorted(classes, labels)
    own = fitted.oof_prediction_[np.arange(150), codes]
    assert fitted.oof_score_ == pytest.approx(-np.log(own).mean(), rel=1e-5)
    held = [np.bincount(codes[h], minlength=len(classes)) for _, h in fitted.splits_]
    assert np.ptp(held, axis=0).max() <= 1  # an integer cv is stratified


def test_an_integer_cv_gives_every_estimator_the_same_shuffled_folds(table):
    X, y = table
    order = np.argsort(y)
    est = MasaRegressor(**KW)
    first = cross_fit(est, X.iloc[order], y[order], cv=3)
    again = cross_fit(est, X.iloc[order], y[order], cv=3)
    np.testing.assert_array_equal(first.oof_prediction_, again.oof_prediction_)
    assert all(np.ptp(held) > 100 for _, held in first.splits_)  # not a block of the sorted rows
    assert sorted(np.concatenate([held for _, held in first.splits_])) == list(range(150))
    for seed in (4, None):
        other = cross_fit(clone(est).set_params(random_state=seed), X.iloc[order], y[order], cv=3)
        for mine, theirs in zip(first.splits_, other.splits_, strict=True):
            np.testing.assert_array_equal(mine[1], theirs[1])
        assert not np.array_equal(other.oof_prediction_, first.oof_prediction_)
    same = cross_fit(est, X.iloc[order], y[order], cv=first.splits_)
    np.testing.assert_array_equal(same.oof_prediction_, first.oof_prediction_)


@pytest.mark.parametrize("kind", ["regression", "classification", "splitter"])
def test_groups_stay_together(table, kind):
    X, y = table
    groups = np.arange(150) // 7
    if kind == "classification":
        fitted = cross_fit(MasaClassifier(**KW), X, y > 0.5, cv=3, groups=groups)
    else:
        cv = GroupKFold(3) if kind == "splitter" else 3
        fitted = cross_fit(MasaRegressor(**KW), X, y, cv=cv, groups=groups)
    assert not any(set(groups[train]) & set(groups[held]) for train, held in fitted.splits_)


def test_rows_that_no_fold_or_several_hold_out(table):
    X, y = table
    fitted = cross_fit(MasaRegressor(**KW), X, y, cv=TimeSeriesSplit(3))
    held = np.concatenate([h for _, h in fitted.splits_])
    rest = np.setdiff1d(np.arange(150), held)
    assert len(rest) and np.isnan(fitted.oof_prediction_[rest]).all()
    error = fitted.oof_prediction_[held] - y[held]
    assert fitted.oof_score_ == pytest.approx(np.sqrt(np.mean(error**2)), rel=1e-6)
    twice = cross_fit(MasaRegressor(**KW), X, y, cv=RepeatedKFold(n_splits=2, n_repeats=2))
    mine = [e.predict(X) for e, (_, h) in zip(twice.estimators_, twice.splits_, strict=True)
            if 5 in h]
    assert len(mine) == 2
    assert twice.oof_prediction_[5] == pytest.approx(np.mean([p[5] for p in mine]), rel=1e-6)


def test_weights_go_with_their_rows_and_rows_without_weight_choose_nothing(table):
    X, y = table
    weight = np.where(np.arange(150) % 5 == 0, 0.0, 1.0 + np.arange(150) % 3)
    est = MasaRegressor(**KW, restore_best=True)
    fitted = cross_fit(est, X, y, cv=KFold(2), sample_weight=weight)
    train, held = next(KFold(2).split(X))
    seen = held[weight[held] > 0]
    one = clone(est).fit(
        X.iloc[train], y[train], weight[train], eval_set=[(X.iloc[seen], y[seen], weight[seen])]
    )
    np.testing.assert_array_equal(fitted.estimators_[0].predict(X), one.predict(X))
    assert np.isfinite(fitted.oof_prediction_).all()
    error = fitted.oof_prediction_ - y
    rmse = np.sqrt(np.average(error**2, weights=weight))
    assert fitted.oof_score_ == pytest.approx(rmse, rel=1e-6)


def test_the_score_is_the_first_metric_of_the_estimator(table):
    X, y = table
    labels = (y > 0.5).astype(int)
    fitted = cross_fit(MasaClassifier(**KW, eval_metric=["auc", "logloss"]), X, labels, cv=3)
    auc = get_metric("auc")(labels, fitted.oof_prediction_[:, 1])
    assert fitted.oof_score_ == pytest.approx(auc)
    two = cross_fit(MasaClassifier(**KW, binary_two_logits=True), X, labels, cv=3)
    assert np.isfinite(two.oof_score_)


def test_several_targets_and_plain_arrays(table):
    X, y = table
    both = np.stack([y, -2 * y], axis=1)
    numbers = X[["a", "b", "c"]].to_numpy()
    fitted = cross_fit(MasaRegressor(**KW), numbers.tolist(), both.tolist(), cv=3)
    assert fitted.oof_prediction_.shape == (150, 2) and fitted.predict(numbers).shape == (150, 2)


@pytest.mark.parametrize("metric", ["logloss", "auc", "accuracy"])
def test_the_scores_are_those_that_the_fits_report(table, metric):
    X, y = table
    X = X.assign(a=X["a"].where(y < 2, 300.0))  # some probabilities are 0 or 1
    est = MasaClassifier(**{**KW, "learning_rate": 0.3}, eval_metric=metric, restore_best=True)
    fitted = cross_fit(est, X, y > 0.5, cv=3)
    assert fitted.fold_scores_.shape == (3,)
    reported = [e.best_score_ for e in fitted.estimators_]
    np.testing.assert_allclose(fitted.fold_scores_, reported, rtol=1e-5)
    if metric != "auc":
        sizes = [len(held) for _, held in fitted.splits_]
        assert fitted.oof_score_ == pytest.approx(np.average(reported, weights=sizes), rel=1e-5)


def test_a_probability_of_one_for_the_wrong_class_costs_what_the_fit_says():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 1))
    y = (X[:, 0] > 0).astype(int)
    X *= 1e3
    y[:3] = 1 - y[:3]
    est = MasaClassifier(**{**KW, "learning_rate": 1.0, "n_epochs": 30, "numeric_scaler": "none"})
    fitted = cross_fit(est, X, y, cv=KFold(2))
    assert np.isin(fitted.oof_prediction_[:3, 1].astype(np.float32), (0, 1)).any()
    last = [e.evals_result_["valid_0"]["logloss"][-1] for e in fitted.estimators_]
    np.testing.assert_allclose(fitted.fold_scores_, last, rtol=1e-5)


def test_the_splitter_sees_the_table(table):
    X, y = table

    class ByKind:
        def get_n_splits(self, X=None, y=None, groups=None):
            return 3

        def split(self, X, y=None, groups=None):
            for kind in "uvw":
                held = (X["kind"] == kind).to_numpy()
                yield np.flatnonzero(~held), np.flatnonzero(held)

    fitted = cross_fit(MasaRegressor(**KW), X, y, cv=ByKind())
    for kind, (_, held) in zip("uvw", fitted.splits_, strict=True):
        assert (X["kind"].iloc[held] == kind).all()


@pytest.fixture
def no_fit(monkeypatch):
    def fit(*args, **kwargs):
        raise AssertionError("a fold was fitted before the mistake was found")

    monkeypatch.setattr(MasaRegressor, "fit", fit)
    monkeypatch.setattr(MasaClassifier, "fit", fit)


half = np.arange(75), np.arange(75, 150)


@pytest.mark.parametrize(
    ("splits", "extra", "match"),
    [
        ([half, (np.arange(80), np.arange(75, 150))], {}, "fold 1 .*5 .*both"),
        ([half, (np.arange(75), np.arange(75, 151))], {}, "fold 1 .*row numbers"),
        ([half, (np.arange(-3, 75), np.arange(75, 100))], {}, "fold 1 .*row numbers"),
        ([half, (np.arange(150) < 75, np.arange(150) >= 75)], {}, "fold 1 .*row numbers"),
        ([half, (np.arange(75), np.arange(0))], {}, "fold 1 .*holds out no rows"),
        ([half], {"groups": np.arange(150) // 2}, "fold 0 .*group"),
        ([half], {"sample_weight": np.arange(150) < 75.0}, "fold 0 .*holds out no rows"),
        ([half], {"sample_weight": np.arange(150) >= 75.0}, "fold 0 .*trains on no rows"),
        ([], {}, "no folds"),
    ],
)
def test_folds_are_checked_before_the_first_fit(table, no_fit, splits, extra, match):
    X, y = table
    with pytest.raises(ValueError, match=match):
        cross_fit(MasaRegressor(**KW), X, y, cv=splits, **extra)


@pytest.mark.parametrize("metric", ["auc", ["auc", "logloss"], get_metric("auc")])
def test_an_auc_that_cannot_choose_the_epoch_is_found_before_the_first_fit(
    table, no_fit, metric
):
    X, _ = table
    y = np.where(np.arange(150) < 75, np.arange(150) % 2, 1)
    est = MasaClassifier(**KW, eval_metric=metric, restore_best=True)
    with pytest.raises(ValueError, match="fold 1 .*single class"):
        cross_fit(est, X, y, cv=TimeSeriesSplit(3))


@pytest.mark.parametrize("option", [dict(restore_best=True), dict(snapshots=[1, 2, 3])])
def test_with_a_validation_fraction_no_prediction_has_seen_its_row(table, option):
    """The rows that are predicted choose nothing: each fold sets some of its own aside."""
    X, y = table
    est = MasaRegressor(**KW, **option, validation_fraction=0.2)
    fitted = cross_fit(est, X, y, cv=3)
    for i, (train, held) in enumerate(fitted.splits_):
        alone = clone(est).set_params(random_state=fitted.estimators_[i].random_state)
        alone.fit(X.iloc[train], y[train])
        np.testing.assert_array_equal(fitted.oof_prediction_[held], alone.predict(X.iloc[held]))
        other = y.copy()
        other[held] = other[held][::-1]
        again = cross_fit(est, X, other, cv=[(train, held)])
        want = cross_fit(est, X, y, cv=[(train, held)])
        np.testing.assert_array_equal(again.oof_prediction_, want.oof_prediction_)
    assert np.isfinite(fitted.oof_score_)


def test_a_validation_fraction_keeps_groups_together(table, monkeypatch):
    X, y = table
    group = np.array(list("abcdefghij"))[np.arange(150) // 15]
    seen, fit = [], MasaRegressor.fit

    def look(self, X_train, y_train, *args, eval_set, **kwargs):
        seen.append((X_train.index, eval_set[0][0].index))
        return fit(self, X_train, y_train, *args, eval_set=eval_set, **kwargs)

    monkeypatch.setattr(MasaRegressor, "fit", look)
    X = X.reset_index(drop=True)
    est = MasaRegressor(**KW, restore_best=True, validation_fraction=0.25)
    fitted = cross_fit(est, X, y, cv=5, groups=group)
    for (train, valid), (fold, held) in zip(seen, fitted.splits_, strict=True):
        assert len(np.unique(group[valid])) == 2 and len(np.unique(group[train])) == 6
        assert not set(group[valid]) & set(group[train])
        assert sorted([*train, *valid]) == sorted(fold) and not set(valid) & set(held)


def test_the_groups_set_aside_have_the_rare_class_too(table):
    """3 of 16 patients are ill, in some of their rows: 4 drawn blindly are often all healthy."""
    X, _ = table
    group = np.arange(150) % 30
    ill = (group % 5 == 0) & (np.arange(150) >= 90)
    for seed in range(8):
        est = MasaClassifier(**{**KW, "random_state": seed}, restore_best=True,
                             validation_fraction=0.25, eval_metric="auc")
        train = np.flatnonzero(group < 16)
        rows, aside = crossfit._set_aside(est, ill, ill.astype(int), None, group, train, seed)
        assert len(np.unique(group[aside])) == 4 and not set(group[aside]) & set(group[rows])
        assert ill[aside].any() and ill[rows].any()
        assert sorted([*rows, *aside]) == train.tolist()
        weight = (group != 3).astype(float)
        rows, aside = crossfit._set_aside(est, ill, ill.astype(int), weight, group, train, seed)
        assert 3 in group[rows] and 3 not in group[aside]


def test_what_a_validation_fraction_in_cross_fit_refuses(table, tmp_path, no_fit):
    X, y = table
    est = MasaRegressor(**KW, restore_best=True, validation_fraction=0.2)
    with pytest.raises(ValueError, match="needs a random_state"):
        cross_fit(clone(est).set_params(random_state=None), X, y, cv=3, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="between 0 and 1"):
        cross_fit(clone(est).set_params(validation_fraction=1.5), X, y, cv=3)
    one = np.arange(150) // 75
    with pytest.raises(ValueError, match="fold 0 trains on no rows"):
        cross_fit(est, X, y, cv=2, groups=one)
    labels = np.r_[np.zeros(146), np.ones(4)].astype(int)  # two of them train each fold
    est = MasaClassifier(**KW, restore_best=True, validation_fraction=0.02, eval_metric="auc")
    with pytest.raises(ValueError, match="fold 0 validates on"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cross_fit(est, X, labels, cv=[(np.r_[:70, 146:147], np.r_[70:146, 147:150])])


def test_a_class_that_a_fold_cannot_train_on(table):
    X, y = table
    labels = np.where(y > 0.5, "yes", "no").astype(object)
    labels[[7]] = "once"
    with pytest.raises(ValueError, match=r"fold \d.*'once'"), pytest.warns(UserWarning):
        cross_fit(MasaClassifier(**KW), X, labels, cv=3)


@pytest.mark.parametrize("y", [np.linspace(0, 1, 150), np.eye(2)[np.arange(150) % 2]])
def test_soft_targets_are_refused_before_any_fit(table, y):
    with pytest.raises(ValueError, match="hard class labels"):
        cross_fit(MasaClassifier(**KW), table[0], y)


def test_other_mistakes(table):
    X, y = table
    with pytest.raises(TypeError, match="eval_set"):
        cross_fit(MasaRegressor(**KW), X, y, eval_set=[(X, y)])
    with pytest.raises(TypeError, match="masamlp estimator"):
        cross_fit(object(), X, y)
    with pytest.raises(ValueError, match="rows"):
        cross_fit(MasaRegressor(**KW), X, y[:-1])
    with pytest.raises(ValueError, match="groups"):
        cross_fit(MasaRegressor(**KW), X, y, cv=3, groups=np.zeros(5))
    with pytest.raises(TypeError, match="positional"):
        cross_fit(MasaRegressor(**KW), X, y, np.ones(150))
    pack = RealPackClassifier(MasaClassifier(**KW))
    with pytest.raises(TypeError, match="RealPack.*one split"):
        cross_fit(pack, X, y > 0.5)


def test_every_fold_has_its_own_checkpoints(table, tmp_path):
    X, y = table
    seen = []
    est = MasaRegressor(**KW, restore_best=True)
    whole = cross_fit(est, X, y, cv=3, checkpoint_dir=tmp_path / "run", callbacks=[seen.append])
    assert len(seen) == 12
    names = sorted(p.name for p in (tmp_path / "run").iterdir())
    assert names == ["fold0", "fold1", "fold2", "folds.npz"]
    seen.clear()
    again = cross_fit(est, X, y, cv=3, checkpoint_dir=tmp_path / "run", callbacks=[seen.append])
    assert not seen  # nothing was left to train
    np.testing.assert_array_equal(whole.oof_prediction_, again.oof_prediction_)


def test_a_run_without_a_seed_can_be_continued(table, tmp_path):
    X, y = table
    est = MasaRegressor(**{**KW, "random_state": None})
    whole = cross_fit(est, X, y, cv=2, checkpoint_dir=tmp_path)
    again = cross_fit(est, X, y, cv=2, checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(whole.oof_prediction_, again.oof_prediction_)


def test_it_can_be_pickled_and_its_estimators_refit(table):
    X, y = table
    fitted = cross_fit(MasaRegressor(**KW, restore_best=True), X, y, cv=2)
    copy = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(copy.predict(X), fitted.predict(X))
    assert np.isfinite(fitted.estimators_[0].refit(X, y).predict(X)).all()


def test_retrieval_models_do_not_read_the_label_of_a_held_out_row():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(300, 4)), rng.integers(0, 2, 300)  # nothing to learn
    kw = {**KW, "model": "modernnca", "n_epochs": 3, "eval_metric": "auc"}
    fitted = cross_fit(MasaClassifier(**kw), X, y, cv=3)
    assert 0.35 < fitted.oof_score_ < 0.65


def test_scores_of_large_targets_are_those_of_the_fit(table):
    X, y = table
    y = 1.7e9 + np.round(y * 50)  # seconds since 1970: float32 holds every 128th
    fitted = cross_fit(MasaRegressor(**KW, restore_best=True), X, y, cv=3)
    best = [min(est.evals_result_["valid_0"]["rmse"]) for est in fitted.estimators_]
    np.testing.assert_allclose(fitted.fold_scores_, best, rtol=1e-6)
    together = np.sqrt(np.mean(np.square(best)))  # folds of one size
    assert fitted.oof_score_ == pytest.approx(together, rel=1e-6)


def test_the_members_of_every_fold_have_seeds_of_their_own(table):
    X, y = table
    est = MasaRegressor(**KW, n_ens=2, member_params=[{"random_state": 6}, {}])
    fitted = cross_fit(est, X, y, cv=4)  # the second member of fold 1 would get 3 + 2 + 1
    for one in fitted.estimators_:
        first, second = one.predict_members(X).reshape(len(X), -1).T
        assert np.abs(first - second).max() > 1e-3
    assert [e.random_state for e in fitted.estimators_] == [3, 6, 8, 10]


@pytest.mark.parametrize("kind", ["splitter", "state"])
def test_a_run_goes_on_with_the_folds_that_it_began_with(table, tmp_path, kind):
    X, y = table

    def cv():  # other folds on every call
        state = np.random.RandomState() if kind == "state" else None
        return KFold(3, shuffle=True, random_state=state)

    seen = []

    def stop(info):
        seen.append(info.epoch)
        if len(seen) == 6:
            raise KeyboardInterrupt

    est = MasaRegressor(**KW)
    with pytest.raises(KeyboardInterrupt):
        cross_fit(est, X, y, cv=cv(), checkpoint_dir=tmp_path, callbacks=[stop])
    with pytest.warns(UserWarning, match="other folds on every call"):
        fitted = cross_fit(est, X, y, cv=cv(), checkpoint_dir=tmp_path)
    with pytest.warns(UserWarning, match="other folds on every call"):
        again = cross_fit(est, X, y, cv=cv(), checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(fitted.oof_prediction_, again.oof_prediction_)
    plain = cross_fit(est, X, y, cv=fitted.splits_)
    np.testing.assert_array_equal(fitted.oof_prediction_, plain.oof_prediction_)


def test_a_folder_with_the_folds_of_another_call_is_refused(table, tmp_path, monkeypatch):
    X, y = table
    est, call = MasaRegressor(**KW), dict(checkpoint_dir=tmp_path)
    cross_fit(est, X, y, cv=3, **call)
    monkeypatch.setattr(MasaRegressor, "fit", None)
    for cv in (4, KFold(3), list(KFold(3).split(X)), KFold(3).split(X)):
        with pytest.raises(ValueError, match="other folds"):
            cross_fit(est, X, y, cv=cv, **call)
    with pytest.raises(ValueError, match="other folds"):
        cross_fit(est, X[:-1], y[:-1], cv=3, **call)


def test_a_metric_that_a_later_fold_lacks_is_found_before_the_first_fit(table, no_fit):
    X, _ = table
    y = np.r_[np.arange(75) % 2, np.ones(75)].astype(float)
    with pytest.raises(ValueError, match="single class"):
        cross_fit(
            MasaRegressor(**KW, eval_metric="auc", restore_best=True), X, y, cv=TimeSeriesSplit(3)
        )
    with pytest.raises(ValueError, match="eval_metric"):
        cross_fit(MasaRegressor(**KW, eval_metric=[]), X, y, cv=3)


@pytest.mark.parametrize("names", [np.arange(50), [f"g{i}" for i in range(50)]])
@pytest.mark.parametrize("missing", [np.nan, None, pd.NaT])
def test_a_row_without_a_group_is_refused(table, no_fit, missing, names):
    X, y = table
    groups = np.repeat(names, 3).tolist()
    groups[7] = missing
    with pytest.raises(ValueError, match="without a group"):
        cross_fit(MasaRegressor(**KW), X, y, cv=3, groups=groups)


def test_a_target_that_a_later_fold_would_refuse_is_found_before_the_first_fit(table, no_fit):
    X, y = table
    y = np.abs(y)
    y[0] = -1.0
    est = MasaRegressor(**KW, objective="poisson")
    folds = [(np.arange(75, 150), np.arange(75)), (np.arange(75), np.arange(75, 150))]
    with pytest.raises(ValueError, match="non-negative"):
        cross_fit(est, X, y, cv=folds)


def test_labels_of_type_object_and_classes_that_only_the_init_model_knows(table):
    X, y = table
    labels = (y > 0.5).astype(int)
    fitted = cross_fit(MasaClassifier(**KW), X, labels.astype(object), cv=3)
    again = cross_fit(MasaClassifier(**KW), X, labels, cv=3)
    np.testing.assert_array_equal(fitted.oof_prediction_, again.oof_prediction_)

    fitted = cross_fit(MasaClassifier(**KW), X, labels.astype(object), cv=StratifiedKFold(3))
    again = cross_fit(MasaClassifier(**KW), X, labels, cv=StratifiedKFold(3))
    np.testing.assert_array_equal(fitted.oof_prediction_, again.oof_prediction_)

    start = MasaClassifier(**KW).fit(X, three(y))
    order = np.argsort(three(y), kind="stable")  # the last fold holds every "top" row
    folds = [(np.setdiff1d(order, held), held) for held in np.split(order, [60, 118])]
    fitted = cross_fit(MasaClassifier(**KW), X, three(y), cv=folds, init_model=start)
    assert fitted.classes_.tolist() == ["low", "mid", "top"]
    assert fitted.oof_prediction_.shape == (150, 3)


def test_a_classifier_and_a_regressor_share_folds_only_through_splits(table):
    X, y = table
    labels = (y > 0.5).astype(int)
    first = cross_fit(MasaClassifier(**KW), X, labels, cv=3)
    held = [h.tolist() for _, h in first.splits_]
    other = cross_fit(MasaRegressor(**KW), X, labels, cv=3)
    assert [h.tolist() for _, h in other.splits_] != held  # not stratified
    same = cross_fit(MasaRegressor(**KW), X, labels, cv=first.splits_)
    assert [h.tolist() for _, h in same.splits_] == held


@pytest.mark.parametrize("cv", [3, StratifiedKFold(3)])
@pytest.mark.parametrize(
    "names",
    [
        [Decimal(0), Decimal(1)],
        [date(2024, 1, 1), date(2024, 1, 2)],
        [pd.Interval(0, 1), pd.Interval(1, 2)],
        [0.5, 1.0],
        [("a",), ("a", "b")],
    ],
)
def test_labels_of_a_type_that_scikit_learn_does_not_know(table, names, cv):
    X, y = table
    codes = (y > 0.5).astype(int)
    labels = pd.Series([names[code] for code in codes], dtype=object)
    fitted = cross_fit(MasaClassifier(**KW), X, labels, cv=cv)
    plain = cross_fit(MasaClassifier(**KW), X, codes, cv=cv)
    assert fitted.classes_.tolist() == names
    np.testing.assert_array_equal(fitted.oof_prediction_, plain.oof_prediction_)


def test_a_splitter_of_ones_own_sees_the_labels(table):
    X, y = table
    codes, seen = (y > 0.5).astype(int), []

    class Own:
        def split(self, X, y=None, groups=None):
            seen.append((y, groups))
            return StratifiedGroupKFold(3).split(X, [str(label) for label in y], groups)

    names, groups = np.array([Decimal(1), Decimal(2)])[codes], pd.Series(np.arange(150) // 2)
    for labels in (codes, codes.tolist(), names, pd.Series(names, index=X.index)):
        cross_fit(MasaClassifier(**KW), X, labels, cv=Own(), groups=groups)
        assert seen[-1][0] is labels and seen[-1][1] is groups


def test_fractions_as_names_of_classes(table):
    X, y = table
    labels = np.where(y > 0.5, 0.5, 1.0).astype(object)
    assert cross_fit(MasaClassifier(**KW), X, labels, cv=3).classes_.tolist() == [0.5, 1.0]


def test_the_target_of_a_row_that_trains_in_no_fold_is_not_checked(table):
    X, y = table
    y = np.abs(y)
    y[-1] = -1.0
    est = MasaRegressor(**KW, objective="poisson")
    assert np.isfinite(cross_fit(est, X, y, cv=TimeSeriesSplit(2)).oof_prediction_[-1])


@pytest.mark.parametrize(
    ("start", "error", "match"),
    [
        (MasaClassifier(**KW), ValueError, "init_model must be fitted"),
        (MasaRegressor(**KW), TypeError, "init_model must be a fitted MasaClassifier"),
    ],
)
def test_an_init_model_is_checked_before_the_target(table, no_fit, start, error, match):
    X, y = table
    with pytest.raises(error, match=match):
        cross_fit(MasaClassifier(**KW), X, y > 0.5, init_model=start)


def test_a_generator_has_to_give_the_same_folds_again(table, tmp_path):
    X, y = table
    est, call = MasaRegressor(**KW), dict(checkpoint_dir=tmp_path)
    whole = cross_fit(est, X, y, cv=KFold(3).split(X), **call)
    again = cross_fit(est, X, y, cv=KFold(3).split(X), **call)
    np.testing.assert_array_equal(whole.oof_prediction_, again.oof_prediction_)
    by_group = GroupKFold(3).split(X, y, np.arange(150) % 50)
    for cv in (by_group, KFold(3, shuffle=True).split(X)):
        with pytest.raises(ValueError, match="other folds.* a list or a splitter with a seed"):
            cross_fit(est, X, y, cv=cv, **call)


def test_the_folds_of_a_splitter_are_compared_not_its_name(table, tmp_path):
    X, y = table

    class Gap:
        def __init__(self, gap):
            self.gap = gap

        def split(self, X, y=None, groups=None):
            yield np.arange(100 - self.gap), np.arange(100, 150)

    est, call = MasaRegressor(**KW), dict(checkpoint_dir=tmp_path)
    cross_fit(est, X, y, cv=Gap(10), **call)
    cross_fit(est, X, y, cv=Gap(10), **call)
    with pytest.raises(ValueError, match="other folds"):
        cross_fit(est, X, y, cv=Gap(20), **call)


def test_a_warning_names_the_folds_that_replace_random_ones(table, tmp_path, recwarn):
    X, y = table

    def fit(n_splits, seed):
        cv = KFold(n_splits, shuffle=True, random_state=np.random.RandomState(seed))
        return cross_fit(MasaRegressor(**KW), X, y, cv=cv, checkpoint_dir=tmp_path)

    first = fit(3, 0)
    fit(3, 0)
    assert not [w for w in recwarn if "folds" in str(w.message)]
    with pytest.warns(UserWarning, match="other folds on every call.*folds.npz.*changed cv"):
        other = fit(3, 1)
    np.testing.assert_array_equal(other.splits_[0][1], first.splits_[0][1])
    with pytest.raises(ValueError, match="other folds"):
        fit(4, 1)


def test_a_refused_call_leaves_no_folds_behind(table, tmp_path):
    X, y = table
    call = dict(checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="both sides"):
        cross_fit(MasaRegressor(**KW), X, y, cv=[(np.arange(80), half[1])], **call)
    assert not list(tmp_path.iterdir())
    cross_fit(MasaRegressor(**KW), X, y, cv=[half], **call)


def test_folds_that_nothing_was_trained_on_may_be_those_of_a_run_in_its_first_epoch(
    table, tmp_path
):
    X, y = table
    call, path = dict(checkpoint_dir=tmp_path), tmp_path / "folds.npz"
    with pytest.raises(ValueError, match="nothing"):
        cross_fit(MasaRegressor(**{**KW, "model": "nothing"}), X, y, cv=3, **call)
    held = path.read_bytes()
    with pytest.raises(ValueError, match="other folds.*folds.npz.*delete it if no run uses it"):
        cross_fit(MasaRegressor(**KW), X, y, cv=2, **call)
    assert path.read_bytes() == held
    path.unlink()
    cross_fit(MasaRegressor(**KW), X, y, cv=2, **call)


def test_random_folds_that_are_alike_by_chance(table, tmp_path):
    """Of three ways to hold out one of three groups, two draws are often the same one."""
    X, y = table
    groups, est = np.arange(150) % 3, MasaRegressor(**KW)

    class Draws(GroupShuffleSplit):
        held = iter([0, 1, 1, 1, 2, 0, 1])

        def split(self, X, y=None, groups=None):
            held = next(self.held)
            yield np.flatnonzero(groups != held), np.flatnonzero(groups == held)

    call = dict(cv=Draws(1), groups=groups, checkpoint_dir=tmp_path)
    first = cross_fit(est, X, y, **call)
    with pytest.warns(UserWarning, match="other folds on every call"):
        again = cross_fit(est, X, y, **call)
    np.testing.assert_array_equal(first.oof_prediction_, again.oof_prediction_)


def test_checkpoints_whose_random_folds_are_lost(table, tmp_path):
    X, y = table
    call = dict(cv=KFold(3, shuffle=True), checkpoint_dir=tmp_path)
    cross_fit(MasaRegressor(**KW), X, y, **call)
    (tmp_path / "folds.npz").unlink()
    with pytest.raises(ValueError, match="belongs to another fit"):  # by its first fold
        cross_fit(MasaRegressor(**KW), X, y, **call, callbacks=[lambda _: pytest.fail("trained")])


@pytest.mark.parametrize("gone, last", [
    ("member000.pt", True), ("*.pt", True), ("member000.pt", False)])
@pytest.mark.parametrize("listed", [False, True])
def test_lost_random_folds_are_missed_before_the_first_one_is_trained_again(
    table, tmp_path, gone, last, listed
):
    """Its checkpoint is gone too, as after a call that said to delete it."""
    X, y = table
    est, call = MasaRegressor(**KW, n_ens=2), dict(checkpoint_dir=tmp_path)
    cross_fit(est, X, y, cv=KFold(3, shuffle=True), **call)
    folder = "fold0" if last else "fold*"
    for path in (tmp_path / "folds.npz", *tmp_path.glob(f"{folder}/{gone}")):
        path.unlink()
    cv = KFold(3, shuffle=True)
    with pytest.raises(ValueError, match="fold [01].* another fit.* delete folds.npz and fold0, "
                                         f"fold1 .* in {tmp_path}"):
        cross_fit(est, X, y, cv=cv.split(X) if listed else cv, **call,
                  callbacks=[lambda _: pytest.fail("trained")])


def test_the_folds_that_still_fit_can_stay(table, tmp_path):
    """The target of the last row is corrected, which only the last fold gets to see."""
    X, y = table
    est, call = MasaRegressor(**KW), dict(cv=TimeSeriesSplit(3), checkpoint_dir=tmp_path)
    first = cross_fit(est, X, y, **call)
    new = y.copy()
    new[-1] += 1.0
    words = r"fold 2: .* Fold 1 still fits. .* only .*fold2. To begin anew"
    with pytest.raises(ValueError, match=words):
        cross_fit(est, X, new, **call)
    for path in (tmp_path / "fold2").glob("member*.pt"):
        path.unlink()
    again = cross_fit(est, X, new, **call)
    np.testing.assert_array_equal(first.estimators_[1].predict(X), again.estimators_[1].predict(X))
    y[0] += 1.0
    with pytest.raises(ValueError, match="fold 0: ") as given:
        cross_fit(est, X, y, **call)
    assert "still fits" not in str(given.value)


@pytest.mark.parametrize("gone", [[], [0], [1], [0, 2]])
def test_folds_that_a_new_process_draws_again_go_on_without_their_file(table, tmp_path, gone):
    X, y = table
    seen = []

    def call():  # as in a script that sets the seed once
        np.random.seed(0)
        return cross_fit(MasaRegressor(**KW, n_ens=2), X, y, cv=KFold(3, shuffle=True),
                         checkpoint_dir=tmp_path, callbacks=[seen.append])

    whole = call()
    for path in (tmp_path / "folds.npz", *(p for i in gone for p in tmp_path.glob(f"fold{i}/*"))):
        path.unlink()
    seen.clear()
    again = call()
    assert len(seen) == len(gone) * 2 * 4  # members and epochs
    np.testing.assert_array_equal(whole.oof_prediction_, again.oof_prediction_)
    np.testing.assert_array_equal(whole.fold_scores_, again.fold_scores_)
    for one, other in zip(whole.estimators_, again.estimators_, strict=True):
        assert one.random_state == other.random_state
        np.testing.assert_array_equal(one.predict(X), other.predict(X))


def test_a_number_of_folds_is_drawn_once(table, tmp_path, monkeypatch):
    X, y = table
    est, groups, calls = MasaRegressor(**KW), np.arange(150) % 50, []
    cross_fit(est, X, y, cv=3, checkpoint_dir=tmp_path)
    (tmp_path / "folds.npz").unlink()
    split = GroupKFold.split
    monkeypatch.setattr(
        GroupKFold, "split", lambda self, *args: calls.append(1) or split(self, *args)
    )
    with pytest.raises(ValueError, match="belongs to another fit"):
        cross_fit(est, X, y, cv=3, groups=groups, checkpoint_dir=tmp_path)
    assert calls == [1]
    cross_fit(est, X, y, cv=3, checkpoint_dir=tmp_path / "other")
    with pytest.raises(ValueError, match="other folds"):
        cross_fit(est, X, y, cv=3, groups=groups, checkpoint_dir=tmp_path / "other")
    assert calls == [1, 1]


def test_index_labels_are_not_taken_for_row_numbers(table, no_fit):
    X, y = table
    class Past:
        def split(self, X, y=None, groups=None):
            yield X.index[:100], X.index[100:]

    with pytest.raises(ValueError, match="labels of the index.*row numbers"):
        cross_fit(MasaRegressor(**KW), X, y, cv=Past())
    with pytest.raises(ValueError, match="labels of the index.*row numbers"):
        cross_fit(MasaRegressor(**KW), X, y, cv=[(X.index[:100], X.index[100:])])
    rows = pd.RangeIndex(150)  # the error also has the way for those who gave row numbers
    with pytest.raises(ValueError, match=r"to_numpy\(\)"):
        cross_fit(MasaRegressor(**KW), X, y, cv=[(rows[:100], rows[100:])])


def test_index_labels_that_are_row_numbers_are_taken(table):
    X, y = table
    X = X.reset_index(drop=True)
    fitted = cross_fit(MasaRegressor(**KW), X, y, cv=[(X.index[:100], X.index[100:])])
    assert np.isnan(fitted.oof_prediction_[:100]).all()


@pytest.mark.parametrize("seed", range(40))
def test_folds_by_time(seed):
    """Against the rule row by row: what was complete ``gap`` days before the first held-out row
    trains, and the held-out windows follow each other up to the first row that is not."""
    r = np.random.default_rng(seed)
    n, test_days, gap, n_splits = r.integers(20, 200), r.integers(1, 9), r.integers(0, 4), 4
    time = r.integers(0, 60, n) + 100
    time[(time > 120) & (time < 120 + r.integers(1, 30))] = 120  # maybe a time without rows
    known = time + (r.integers(0, 9, n) if seed % 2 else 5)
    as_of = int(np.quantile(known, 0.9))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        folds = time_folds(time, known=known, as_of=as_of, test_days=test_days, gap=gap,
                           n_splits=n_splits)
    rows = list(zip(range(n), time, known, strict=True))
    limit = min((t for _, t, k in rows if k > as_of), default=10**6)
    last = max(t for _, t, _ in rows if t < limit)
    windows = []
    for train, held in folds:
        ago = (last - time[held].max()) // test_days  # windows since then
        end = last - ago * test_days
        windows.append(ago)
        assert held.tolist() == [i for i, t, _ in rows if end - test_days < t <= end]
        assert (known[held] <= as_of).all()
        assert train.tolist() == [i for i, _, k in rows if k < time[held].min() - gap]
        assert len(train) >= len(held) > 0
    assert windows == sorted(set(windows), reverse=True) and windows[-1] == 0
    skipped = set(range(windows[0])) - set(windows)  # had no rows
    assert not any(last - (a + 1) * test_days < t <= last - a * test_days
                   for a in skipped for _, t, _ in rows)


def test_folds_by_time_are_like_the_prediction_to_come():
    """Three years of days, and today the first prediction is for the day after 15 more."""
    time = np.arange(1096)
    folds = time_folds(time, test_days=7, gap=15)
    assert [int(time[held].min()) for _, held in folds] == [1061, 1068, 1075, 1082, 1089]
    assert [time[held].min() - time[train].max() for train, held in folds] == [16] * 5


def test_rows_that_were_complete_sooner_than_others_do_not_stand_for_their_day():
    """Two parcels a day, and one takes five days: the last days have only the fast one."""
    time, late = np.repeat(np.arange(30), 2), np.tile([0, 5], 30)
    folds = time_folds(time, known=time + late, as_of=29, test_days=5)
    assert time[folds[-1][1]].max() == 24
    for _, held in folds:
        assert late[held].mean() == 2.5
    on_its_way = pd.Series(np.where(time + late <= 29, time + late, np.nan))  # nobody knows when
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(on_its_way, unit="D")
    days = pd.Timestamp("2024-01-01") + pd.to_timedelta(pd.Series(time), unit="D")
    for other in (time_folds(time, known=on_its_way, as_of=29, test_days=5),
                  time_folds(days, known=dates, as_of=pd.Timestamp("2024-01-30"), test_days=5)):
        for fold, same in zip(folds, other, strict=True):
            for a, b in zip(fold, same, strict=True):
                np.testing.assert_array_equal(a, b)


def test_weekly_rows_learn_from_the_week_before():
    """Rows of Mondays, complete on Sunday. The window begins on a Tuesday."""
    time = np.arange(0, 77, 7)
    folds = time_folds(time, known=time + 6, as_of=76, test_days=7)
    assert [time[held].tolist() for _, held in folds] == [[42], [49], [56], [63], [70]]
    assert [time[train].max() for train, _ in folds] == [35, 42, 49, 56, 63]


def test_folds_by_dates_are_those_of_the_day_numbers():
    hours = pd.Series(pd.date_range("2024-01-01", periods=24 * 40, freq="h"))[::-1]
    day = (hours.dt.dayofyear - 1).to_numpy()
    want = time_folds(day, known=day + 2, as_of=36, test_days=7, n_splits=3)
    assert [len(held) for _, held in want] == [7 * 24] * 3
    local = hours.dt.tz_localize("Asia/Tokyo")
    dates = [stamp.date() for stamp in hours]
    late = pd.Timedelta("53h")  # two days later, whatever the hour
    end = pd.Timestamp("2024-02-06 13:00")
    for time, known, as_of in (
        (hours, hours.dt.floor("D") + late, end),
        (hours.to_numpy(), (hours.dt.floor("D") + late).to_numpy(), np.datetime64(end)),
        (local, local.dt.floor("D") + late, end.tz_localize("Asia/Tokyo")),
        (local, (local.dt.floor("D") + late).dt.tz_convert("UTC"),  # the days are those of time
         pd.Timestamp("2024-02-06 01:00", tz="Asia/Tokyo").tz_convert("UTC")),
        (dates, [day + pd.Timedelta("2D") for day in dates], end.date()),
        (pd.Index(day), pd.Series(day + 2.0), 36.0),
    ):
        got = time_folds(time, known=known, as_of=as_of, test_days=7, n_splits=3)
        for fold, other in zip(got, want, strict=True):
            for rows, others in zip(fold, other, strict=True):
                np.testing.assert_array_equal(np.sort(rows), np.sort(others))


def test_what_folds_by_time_refuse():
    time = np.arange(60)
    dates = pd.Series(pd.date_range("2024-01-01", periods=60))
    for match, kwargs in (
        ("as_of", dict(known=time + 1)),
        ("before its time", dict(known=time - 1, as_of=59)),
        ("59 values, but time has 60", dict(known=time[1:], as_of=59)),
        ("test_days", dict(test_days=0)),
        ("test_days", dict(test_days=1.5)),
        ("gap", dict(gap=-2)),
        ("n_splits", dict(n_splits=0)),
        ("both be dates or both be numbers", dict(known=dates, as_of=dates[59])),
        ("both be dates or both be numbers", dict(known=time, as_of=dates[59])),
        ("no fold.*target of row 0, of day 0, was not complete", dict(known=time + 16, as_of=5)),
        ("no fold.*row 0, .* target an end, such as", dict(known=time + 16.0, as_of=5)),
        ("no fold.*day 4 .* 0 rows .* 40.* more days",
         dict(known=time + 16, as_of=59, test_days=40)),
    ):
        with pytest.raises(ValueError, match=match):
            time_folds(time, **{"test_days": 7, **kwargs})
    for wrong in (["2024-01-01"] * 60, dates.dt.to_period("D"), time + 0.5, time > 3,
                  np.r_[time[1:], np.nan]):
        with pytest.raises(ValueError, match="time must hold dates or whole numbers.*to_datetime"):
            time_folds(wrong, test_days=7)
    for wrong in (dates.dt.strftime("%Y%m%d").astype(int), dates.astype("int64"),
                  (dates + 20 * (dates - dates[0])).dt.strftime("%Y%m").astype(int),  # 4 years
                  (dates + 20 * (dates - dates[0])).dt.strftime("%Y%V").astype(int),
                  (dates + 20 * (dates - dates[0])).dt.strftime("%Y%j").astype(int),
                  np.repeat([202450, 202451, 202452, 202501, 202502, 202503], 10),
                  np.repeat([2411, 2412, 2501, 2502, 2503, 2504], 10),
                  np.repeat([2450, 2451, 2452, 2501, 2502, 2503], 10),  # weeks
                  np.repeat([911, 912, 1001, 1002, 1003, 1004], 10),
                  np.repeat([20233, 20234, 20241, 20242, 20243, 20244], 10),
                  dates.dt.strftime("%y%m%d").astype(int)):
        with pytest.raises(ValueError, match="time does not count days"):
            time_folds(wrong, test_days=7)
    with pytest.warns(UserWarning, match="3 of 5 folds.*day 18 .* 2 rows .* 7") as given:
        folds = time_folds(time, known=time + 16, as_of=61, test_days=7)
    assert given[0].filename == __file__ and len(folds) == 3
    assert len(folds[0][0]) == 9  # at least the seven that it holds out


def test_day_numbers_that_look_a_little_like_dates_are_taken():
    for first in (0, 1, 19_000, 45_292, 190_054, 738_000, 2_460_000):  # of several calendars
        folds = time_folds(first + np.arange(400), test_days=7)
        assert len(folds) == 5
    for step in (7, 10):
        assert len(time_folds(19_723 + step * np.arange(60), test_days=step)) == 5
    weeks = 202401 + np.arange(52)  # of one year: they count
    assert len(time_folds(weeks, test_days=4)) == 5


@pytest.mark.parametrize("seed", range(10))
def test_a_prediction_on_the_day_of_the_table(seed):
    """For whether a customer of today leaves within some days, all until today is known."""
    r = np.random.default_rng(seed)
    time = np.sort(r.integers(0, 60, 200))
    known = time + r.integers(0, 6)
    folds = time_folds(time, known=known, as_of=59, test_days=3, gap=-1)
    for train, held in folds:
        first = time[held].min()
        begin = time[folds[-1][1]].max() + 1 - 3 * np.ceil(
            (time[folds[-1][1]].max() + 1 - first) / 3)
        assert train.tolist() == np.flatnonzero((known <= first) & (time < begin)).tolist()


def test_a_row_that_never_gets_its_target_is_named():
    """Three shops, the sales of the next 7 days. One was closed on day 100."""
    day, shop = np.repeat(np.arange(400), 3), np.tile(np.arange(3), 400)
    there = (shop < 2) | (day <= 100)
    day, shop = day[there], shop[there]
    known = np.where((shop == 2) & (day > 93), np.nan, day + 7.0)
    known[known > 399] = np.nan
    call = dict(known=known, as_of=399, test_days=7)
    said = "no fold holds out day 94 or .* row 284, .* on 399, and .* 20 others of the 619 rows"
    with pytest.warns(UserWarning, match=said) as given:
        time_folds(day, **call)
    assert len(given) == 1 and given[0].filename == __file__
    stays = ~((shop == 2) & (day > 93))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        folds = time_folds(day[stays], **{**call, "known": known[stays]})
        assert day[stays][folds[-1][1]].max() == 392
        # A target with an end: the last 30 days have to wait, all of their rows.
        folds = time_folds(np.arange(400), known=np.arange(400) + 30, as_of=399, test_days=7)
        assert folds[-1][1].max() == 369


def test_a_shop_whose_targets_are_late_ends_the_folds_of_the_others():
    """Those of one shop take 7 days, those of the other one 37. Nobody waits longer."""
    time, shop = np.repeat(np.arange(60), 2), np.tile([0, 1], 60)
    known = time + np.where(shop == 1, 37, 7)
    said = "no fold holds out day 23 .* row 47, .* 43 others of the 74 rows from that day on"
    with pytest.warns(UserWarning, match=said):
        folds = time_folds(time, known=known, as_of=59, test_days=3, n_splits=1)
    assert time[folds[-1][1]].max() == 22


def test_days_without_rows_are_lost_as_well():
    """One row a week, and that of day 98 waits. Six weeks are not held out, not six days."""
    time = 7 * np.arange(20)
    known = time + 6.0
    known[14] = np.nan
    call = dict(as_of=139, test_days=7)
    with pytest.warns(UserWarning, match="day 98 .* row 14, .* 0 others of the 6 rows"):
        folds = time_folds(time, known=known, **call)
    assert time[folds[-1][1]].max() == 91
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        known[14], known[19] = 104, np.nan  # the last day alone: nothing is lost behind it
        assert time[time_folds(time, known=known, **call)[-1][1]].max() == 126
        month = np.arange(400) // 30 * 30 + 29.0  # known, and up to 29 days ahead
        assert np.arange(400)[time_folds(
            np.arange(400), known=month, as_of=388, test_days=1)[-1][1]].max() == 359


def test_rows_that_wait_every_day_are_named():
    """An invoice of every day is never paid: no day is complete, but the others were."""
    time = np.repeat(np.arange(10), 3)
    known = np.where((np.arange(30) % 3 == 2) & (time >= 4), np.nan, time)
    said = "day 4 .* row 14, .* 5 others of the 18 rows from that day on"
    with pytest.warns(UserWarning, match=said):
        [(train, held)] = time_folds(time, known=known, as_of=9, test_days=2, n_splits=1)
    assert np.unique(time[held]).tolist() == [2, 3]


def test_rows_without_a_target_yet(table):
    """Leaving them out would leave the quick ones of their day."""
    X, y = table
    time = np.arange(150) // 3
    known = time + np.tile([0, 5, 5], 50)
    y = y.copy()
    y[known > 49] = np.nan
    folds = time_folds(time, known=known, as_of=49, test_days=5, n_splits=2)
    fitted = cross_fit(MasaRegressor(**KW), X, y, cv=folds)
    whole = cross_fit(MasaRegressor(**KW), X, table[1], cv=folds)
    np.testing.assert_array_equal(fitted.oof_prediction_, whole.oof_prediction_)
    assert fitted.oof_score_ == whole.oof_score_
    kinds = pd.Series(np.where(np.isnan(y), None, np.where(y > 0, "up", "down")))
    fitted = cross_fit(MasaClassifier(**KW), X, kinds, cv=folds)
    assert fitted.classes_.tolist() == ["down", "up"]
    row = np.flatnonzero(np.isnan(y))[0]
    for target in (y, pd.Series(y), y[:, None], kinds):
        est = MasaClassifier(**KW) if target is kinds else MasaRegressor(**KW)
        with pytest.raises(ValueError, match=f"row {row} has no target"):
            cross_fit(est, X, target, cv=3)
    listed = ["up" if value > 0 else "down" for value in y]
    listed[row] = np.nan  # which NumPy would turn into the string "nan"
    with pytest.raises(ValueError, match=f"row {row} has no target"):
        cross_fit(MasaClassifier(**KW), X, listed, cv=3)


def test_rows_without_a_target_do_not_choose_the_times_of_the_folds(table):
    X, _ = table
    time = np.random.default_rng(0).permutation(np.arange(1.0, 151))
    y = np.column_stack([time, np.ones(150)])
    y[0, 0] = 0.5
    folds = [(np.arange(0, 40), np.arange(40, 70)), (np.arange(40, 70), np.arange(0, 40))]
    want = cross_fit(MasaSurvival(**KW), X[:70], y[:70], cv=folds)
    y[70:] = np.nan
    got = cross_fit(MasaSurvival(**KW), X, y, cv=folds)
    np.testing.assert_array_equal(got.estimators_[0].times_, want.estimators_[0].times_)
    assert got.oof_score_ == want.oof_score_


def test_few_rows_do_not_choose_an_epoch_unnoticed(table):
    X, y = table
    folds = time_folds(np.arange(150) // 3, test_days=1, n_splits=3)
    with pytest.warns(UserWarning, match="fold 0 validates on only 3 rows.*3 of 3 folds"):
        cross_fit(MasaRegressor(**KW, restore_best=True), X, y, cv=folds)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cross_fit(MasaRegressor(**KW), X, y, cv=folds)
    folds = time_folds(np.arange(150) // 25, test_days=1, n_splits=2)
    rare, few = np.arange(150) % 3 == 0, "fold 0 validates on only 5 rows outside .*2 of 2 folds"
    for labels, warns in ((np.arange(150) % 5 == 0, True), (np.arange(150) % 7, False),
                          (rare.astype(int) + (np.arange(150) % 6 == 0), True)):
        est = MasaClassifier(**KW, restore_best=True, eval_metric="accuracy")
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            cross_fit(est, X, labels, cv=folds)
        assert len(given) == warns
    with pytest.warns(UserWarning, match=few):
        cross_fit(est, X, np.arange(150) % 5 == 0, cv=folds)


def test_folds_of_groups_share_out_a_rare_class():
    """Four patients of forty are ill, each with another number of rows."""
    patient = np.repeat(np.arange(40), np.arange(40) % 7 + 1)
    ill = np.isin(patient, (3, 8, 21, 33)).astype(int)
    X = np.random.default_rng(0).normal(size=(len(ill), 2)).astype(np.float32)
    fitted = cross_fit(MasaClassifier(**{**KW, "n_epochs": 1}), X, ill, groups=patient, cv=4)
    assert [len(set(patient[held][ill[held] == 1])) for _, held in fitted.splits_] == [1] * 4


def test_a_group_with_one_target_counts_once_for_the_choice_of_the_epoch():
    """Twelve patients of a hundred rows each, and two of them are ill: one in each fold."""
    X = np.random.default_rng(0).normal(size=(1200, 2)).astype(np.float32)
    patient = np.repeat(np.arange(12), 100)
    ill = np.isin(patient, (3, 8)).astype(int)
    est = MasaClassifier(**{**KW, "n_epochs": 1}, restore_best=True, eval_metric="auc")
    said = "only 1 rows outside its largest class, where a group counts once .* in each fold"
    with pytest.warns(UserWarning, match=said):
        cross_fit(est, X, ill, groups=patient, cv=2)
    with pytest.warns(UserWarning, match="only 6 rows, .* once: .* in each fold"):
        cross_fit(MasaRegressor(**{**KW, "n_epochs": 1}, restore_best=True), X, patient / 12,
                  groups=patient, cv=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        varies = np.where(patient < 6, X[:, 0] > 0, 0)  # within the patients, too
        cross_fit(est, X, varies, groups=patient, cv=2)
        cross_fit(est.set_params(restore_best=False), X, ill, groups=patient, cv=2)


def test_an_ill_patient_with_most_of_the_rows_is_still_one():
    """The patients that are ill have 300 rows each, the healthy ones 10."""
    size = np.r_[300, 300, np.full(20, 10)]
    patient = np.repeat(np.arange(22), size)
    ill = (patient < 2).astype(int)
    X = np.random.default_rng(0).normal(size=(800, 2)).astype(np.float32)
    rows = np.arange(800)
    folds = [(rows[patient % 2 != k], rows[patient % 2 == k]) for k in (0, 1)]
    est = MasaClassifier(**{**KW, "n_epochs": 1}, restore_best=True, eval_metric="auc")
    for odd, n in ((0, 1), (3, 4)):  # rows of an ill patient without a finding
        labels = ill.copy()
        labels[:odd] = labels[300:300 + odd] = 0
        with pytest.warns(UserWarning, match=f"fold 0 validates on only {n} rows .*2 of 2 folds"):
            cross_fit(est, X, labels, groups=patient, cv=folds)


@pytest.mark.parametrize("late, test_days", [(30, 7), (30, 1), (14, 7), (0, 3)])
def test_the_days_that_a_late_target_needs(late, test_days):
    enough = 2 * late + 2 * test_days
    for days, fits in ((enough, True), (enough - 1, False)):
        time = np.arange(days)
        options = dict(known=time + late, as_of=days - 1, test_days=test_days, n_splits=1)
        if fits:
            assert len(time_folds(time, **options)) == 1
        else:
            with pytest.raises(ValueError, match="no fold.*a target that is complete sooner"):
                time_folds(time, **options)


def test_a_fold_that_diverges_is_named(table, monkeypatch):
    X, y = table
    fit = MasaRegressor.fit

    def diverges(self, X, y, *args, **kwargs):
        if self.random_state == KW["random_state"] + 2:
            raise NonFiniteError("Training loss became non-finite at epoch 12")
        return fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(MasaRegressor, "fit", diverges)
    with pytest.raises(NonFiniteError, match="^fold 2: Training loss .* epoch 12$"):
        cross_fit(MasaRegressor(**KW), X, y, cv=4)


def test_what_every_fold_has_to_say_is_said_once(table):
    X, y = table
    est = MasaRegressor(**{**KW, "n_epochs": 1, "model": "realmlp", "model_params": None},
                        ens_mode="vectorized", n_ens=2, compile=True)
    with pytest.warns(UserWarning, match="compile") as given:
        cross_fit(est, X, y, cv=3)
    assert len(given) == 1 and given[0].filename == __file__


def test_the_folds_by_time_of_the_readme(table):
    """Several series, with rows in any order."""
    X, y = table
    time = pd.Series(np.random.default_rng(1).permutation(np.repeat(np.arange(50), 3)))
    time.index = np.arange(150)[::-1]  # labels that are not positions
    text = (Path(__file__).parents[1] / "README.md").read_text()
    code = "from masamlp import time_folds" + text.split("from masamlp import time_folds")[1]
    names = {"cross_fit": cross_fit, "estimator": MasaRegressor(**KW), "X": X, "y": y,
             "time": time, "known": time + 2, "as_of": 49}
    exec(code.split("```")[0], names)
    fitted = names["fitted"]
    held = np.concatenate([rows for _, rows in fitted.splits_])
    assert len(fitted.splits_) == 5 and time.iloc[held].max() == 47
    np.testing.assert_array_equal(
        np.sort(np.flatnonzero(np.isfinite(fitted.oof_prediction_))), np.sort(held))


def test_a_column_made_from_targets_needs_folds_one_by_one(table):
    """As the README says: each fold gets the column that its own training rows give."""
    X, y = table
    fitted = []
    for train, held in time_folds(np.arange(150) // 3, test_days=5, n_splits=2):
        mean = pd.Series(y[train]).groupby(X["kind"].to_numpy()[train]).mean()
        X_i = X.assign(mean=X["kind"].map(mean).astype(float))
        fitted.append(cross_fit(MasaRegressor(**KW), X_i, y, cv=[(train, held)]))
        assert np.isfinite(fitted[-1].oof_prediction_).sum() == len(held)


def test_the_error_says_how_to_go_on_with_the_folds_of_a_generator(table, tmp_path):
    X, y = table
    est, call = MasaRegressor(**KW), dict(checkpoint_dir=tmp_path)
    first = cross_fit(est, X, y, cv=KFold(3, shuffle=True).split(X), **call)
    with pytest.raises(ValueError, match="other folds") as err:
        cross_fit(est, X, y, cv=KFold(3, shuffle=True).split(X), **call)
    names = {"np": np}
    exec(str(err.value).split("`")[1], names)
    again = cross_fit(est, X, y, cv=names["cv"], **call)
    np.testing.assert_array_equal(first.oof_prediction_, again.oof_prediction_)


def test_checkpoints_of_unknown_folds_do_not_get_those_of_a_wrong_call(table, tmp_path):
    X, y = table
    est, call = MasaRegressor(**KW), dict(checkpoint_dir=tmp_path)
    whole = cross_fit(est, X, y, cv=3, **call)
    (tmp_path / "folds.npz").unlink()
    with pytest.raises(ValueError, match="belongs to another fit"):
        cross_fit(est, X, y, cv=2, **call)
    again = cross_fit(est, X, y, cv=3, **call)
    np.testing.assert_array_equal(whole.oof_prediction_, again.oof_prediction_)


@pytest.mark.parametrize("links", [True, False])
def test_two_processes_that_start_at_once_use_the_same_folds(table, tmp_path, monkeypatch, links):
    X, y = table
    save, first = np.savez_compressed, []

    def call():
        cv = KFold(3, shuffle=True)
        return cross_fit(MasaRegressor(**KW), X, y, cv=cv, checkpoint_dir=tmp_path)

    def late(*args, **kwargs):  # the other process is done before this one has written
        monkeypatch.setattr(np, "savez_compressed", save)
        first.append(call())
        save(*args, **kwargs)

    def no_link(*args):
        raise OSError("links are not supported")

    monkeypatch.setattr(np, "savez_compressed", late)
    if not links:
        monkeypatch.setattr(os, "link", no_link)
    with pytest.warns(UserWarning, match="other folds on every call"):
        second = call()
    np.testing.assert_array_equal(second.oof_prediction_, first[0].oof_prediction_)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["fold0", "fold1", "fold2", "folds.npz"]


@pytest.mark.parametrize("size", [0, 200])
def test_unreadable_folds_are_named(table, tmp_path, monkeypatch, size):
    X, y = table
    est, call = MasaRegressor(**KW), dict(cv=3, checkpoint_dir=tmp_path)
    whole = cross_fit(est, X, y, **call)
    path = tmp_path / "folds.npz"
    path.write_bytes(path.read_bytes()[:size])  # a power cut
    with pytest.raises(ValueError, match="folds.npz is damaged. Delete it"):
        cross_fit(est, X, y, **call)
    path.unlink()
    path.mkdir()  # not damaged: the error of the system says what it is
    with pytest.raises(OSError, match="folds.npz"):
        cross_fit(est, X, y, **call)
    path.rmdir()

    def full(*args, **kwargs):
        raise MemoryError

    path.touch()
    with monkeypatch.context() as patch, pytest.raises(MemoryError):
        patch.setattr(np, "load", full)
        cross_fit(est, X, y, **call)
    path.unlink()
    again = cross_fit(est, X, y, **call)
    np.testing.assert_array_equal(whole.oof_prediction_, again.oof_prediction_)


def test_a_column_that_is_new_in_every_fold_is_named_once():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"shop": [f"s{i // 40}" for i in range(200)], "x": rng.normal(size=200)})
    est = MasaRegressor(n_epochs=2, device="cpu", model_params={"d": 8, "n_blocks": 1})
    with pytest.warns(UserWarning) as said:
        cross_fit(est, X, X["x"], cv=5, groups=X["shop"])
    assert sum("no row of column 'shop'" in str(w.message) for w in said) == 1


def test_an_old_init_model_reads_lists_as_it_did(monkeypatch):
    rows = [[bool(i % 2), float(i)] for i in range(40)]
    y = np.arange(40.0)
    est = MasaRegressor(n_epochs=1, device="cpu", model_params={"d": 8, "n_blocks": 1},
                        categorical_features=[0])
    start = clone(est).fit(np.asarray(rows), y)
    start.preprocessor_.times_in_seconds_ = False  # as if fitted before 0.17
    seen = []
    fit = MasaRegressor.fit
    monkeypatch.setattr(MasaRegressor, "fit", lambda self, X, *args, **kwargs: seen.append(
        X) or fit(self, X, *args, **kwargs))
    cross_fit(est, rows, y, cv=2, init_model=start)
    assert [X.dtype for X in seen] == [np.float64] * 2


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_all_folds_name_a_strange_table_once(method):
    X = np.random.default_rng(0).normal(size=(90, 2))
    est = MasaClassifier(model="realmlp", n_epochs=0, device="cpu")
    fitted = cross_fit(est, X, X[:, 0] > 0, cv=3)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        getattr(fitted, method)(np.column_stack([np.full(40, np.nan), X[:40, 1]]))
    assert len(said) == 1


def test_answer_on_rows_with_labels():
    rows = np.arange(61)
    y = (rows % 2).astype(float)
    x = pd.DataFrame(dict(copy=y, paid=np.where(y, rows, np.nan)))
    y[-1] = np.nan
    with pytest.warns(UserWarning) as caught:
        cross_fit(MasaClassifier(**KW), x, y, cv=KFold(2).split(rows[:-1]))
    for name in ("copy", "paid"):
        assert sum(f"'{name}'" in str(w.message) for w in caught) == 1
