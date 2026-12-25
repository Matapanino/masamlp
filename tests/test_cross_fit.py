"""cross_fit: one fit per fold, predictions for the rows that each held out, and their mean."""

import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, RepeatedKFold, TimeSeriesSplit

from masamlp import MasaClassifier, MasaRegressor, RealPackClassifier, cross_fit
from masamlp.core.metrics import get_metric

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


def test_an_integer_cv_shuffles_with_the_seed_of_the_estimator(table):
    X, y = table
    order = np.argsort(y)
    est = MasaRegressor(**KW)
    first = cross_fit(est, X.iloc[order], y[order], cv=3)
    again = cross_fit(est, X.iloc[order], y[order], cv=3)
    np.testing.assert_array_equal(first.oof_prediction_, again.oof_prediction_)
    assert all(np.ptp(held) > 100 for _, held in first.splits_)  # not a block of the sorted rows
    assert sorted(np.concatenate([held for _, held in first.splits_])) == list(range(150))
    other = cross_fit(clone(est).set_params(random_state=4), X.iloc[order], y[order], cv=3)
    assert other.splits_[0][1].tolist() != first.splits_[0][1].tolist()
    free = cross_fit(clone(est).set_params(random_state=None), X, y, cv=2)
    assert np.isfinite(free.oof_prediction_).all()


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
        X.iloc[train], y[train], weight[train], eval_set=[(X.iloc[seen], y[seen])]
    )
    np.testing.assert_array_equal(fitted.estimators_[0].predict(X), one.predict(X))
    assert np.isfinite(fitted.oof_prediction_).all()
    error = (fitted.oof_prediction_ - y)[weight > 0]
    assert fitted.oof_score_ == pytest.approx(np.sqrt(np.mean(error**2)), rel=1e-6)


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


def test_every_fold_has_its_own_checkpoints(table, tmp_path):
    X, y = table
    seen = []
    est = MasaRegressor(**KW, restore_best=True)
    whole = cross_fit(est, X, y, cv=3, checkpoint_dir=tmp_path / "run", callbacks=[seen.append])
    assert len(seen) == 12
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["fold0", "fold1", "fold2"]
    seen.clear()
    again = cross_fit(est, X, y, cv=3, checkpoint_dir=tmp_path / "run", callbacks=[seen.append])
    assert not seen  # nothing was left to train
    np.testing.assert_array_equal(whole.oof_prediction_, again.oof_prediction_)


def test_it_can_be_pickled_and_its_estimators_refit(table):
    X, y = table
    fitted = cross_fit(MasaRegressor(**KW, restore_best=True), X, y, cv=2)
    copy = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(copy.predict(X), fitted.predict(X))
    assert np.isfinite(fitted.estimators_[0].refit(X, y).predict(X)).all()


def test_realpack_searches_in_every_fold(table):
    X, y = table
    pack = RealPackClassifier(
        MasaClassifier(**KW), search_space={"learning_rate": [0.01, 0.02, 0.04]},
        n_members=3, top_k=2, random_state=1,
    )
    fitted = cross_fit(pack, X, y > 0.5, cv=2)
    assert [e.random_state for e in fitted.estimators_] == [1, 4]
    assert fitted.oof_prediction_.shape == (150, 2) and np.isfinite(fitted.oof_score_)


def test_retrieval_models_do_not_read_the_label_of_a_held_out_row():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(300, 4)), rng.integers(0, 2, 300)  # nothing to learn
    kw = {**KW, "model": "modernnca", "n_epochs": 3, "eval_metric": "auc"}
    fitted = cross_fit(MasaClassifier(**kw), X, y, cv=3)
    assert 0.35 < fitted.oof_score_ < 0.65
