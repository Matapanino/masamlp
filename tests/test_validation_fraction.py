"""validation_fraction holds out the rows that early stopping looks at."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, cross_val_score

from masamlp import MasaClassifier, MasaRegressor, tabm_params

KW = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=3, batch_size=32,
          restore_best=True, numeric_scaler="none", device="cpu")  # fmt: skip


@pytest.fixture
def table():
    """Every row's first input is its number, 100 rows of class 0 and 20 of class 1."""
    rng = np.random.default_rng(0)
    X = np.stack([np.arange(120.0), rng.normal(size=120)], axis=1)
    return X, np.where(np.arange(120) % 6 == 0, "rare", "common")


def rows_seen(est, X, y, method="fit", **fit):
    """The rows that reach the training batches."""
    seen = set()

    def record(batch):
        seen.update(batch.x_num[:, 0].int().tolist())
        return batch

    getattr(est.set_params(batch_transform=record), method)(X, y, **fit)
    return sorted(seen)


def test_the_share_is_held_out_by_class_and_seed(table):
    X, y = table
    est = MasaClassifier(**KW, validation_fraction=0.25)
    seen = rows_seen(est, X, y)
    held = np.setdiff1d(np.arange(120), seen)
    assert len(held) == 30 and (y[held] == "rare").sum() == 5
    assert len(est.evals_result_["valid_0"]["logloss"]) == 3
    assert rows_seen(est, X, y) == seen
    assert rows_seen(est.set_params(random_state=1), X, y) != seen


def test_it_equals_an_eval_set_of_the_same_rows(table):
    X, y = table
    frame = pd.DataFrame(X, columns=["row", "x"], index=np.arange(120)[::-1])
    est = MasaClassifier(**KW, validation_fraction=0.25)
    seen = rows_seen(est, X, y)
    held = np.setdiff1d(np.arange(120), seen)
    given = MasaClassifier(**KW).fit(X[seen], y[seen], eval_set=[(X[held], y[held])])
    np.testing.assert_array_equal(est.predict_proba(X), given.predict_proba(X))
    assert est.evals_result_ == given.evals_result_
    est.fit(frame, pd.Series(y))
    np.testing.assert_array_equal(est.predict_proba(frame), given.predict_proba(X))


def test_weights_stay_with_their_rows_and_hidden_rows_are_not_held_out(table):
    X, _ = table
    y = X[:, 1]
    weight = 1.0 + np.arange(120)
    weight[:60] = 0.0
    est = MasaRegressor(**KW, validation_fraction=0.1)
    seen = rows_seen(est, X, np.where(weight == 0, 1e30, y), sample_weight=weight)
    held = np.setdiff1d(np.arange(120), seen)
    assert len(held) == 6 and held.min() >= 60
    given = MasaRegressor(**KW).fit(
        X[seen], y[seen], sample_weight=weight[seen], eval_set=[(X[held], y[held], weight[held])]
    )
    assert est.evals_result_ == given.evals_result_
    np.testing.assert_array_equal(est.predict(X), given.predict(X))


def test_every_row_trains_when_nothing_is_selected_or_an_eval_set_is_given(table):
    X, y = table
    est = MasaClassifier(**KW, validation_fraction=0.25)
    assert len(rows_seen(est, X, y, eval_set=[(X, y)])) == 120
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(rows_seen(est, X, y, method="refit")) == 120
    with pytest.warns(UserWarning, match="validation_fraction"):
        assert len(rows_seen(est.set_params(restore_best=False), X, y)) == 120


def test_model_selection_works_with_an_early_stopping_preset(table):
    X, y = table
    params = {**tabm_params(k=2), "n_epochs": 2, "device": "cpu", "validation_fraction": 0.2}
    params["model_params"] = {**params["model_params"], "d": 8, "n_bins": 4}
    assert np.isfinite(cross_val_score(MasaClassifier(**params), X, y, cv=2)).all()
    search = GridSearchCV(MasaRegressor(**params), {"learning_rate": [1e-3, 1e-2]}, cv=2)
    assert np.isfinite(search.fit(X, X[:, 1]).cv_results_["mean_test_score"]).all()


def test_without_a_seed_two_fits_hold_out_different_rows(table, tmp_path):
    X, y = table
    est = MasaClassifier(**KW, validation_fraction=0.25, random_state=None)
    assert rows_seen(est, X, y) != rows_seen(est, X, y)
    with pytest.raises(ValueError, match="validation_fraction needs a random_state"):
        est.fit(X, y, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("option", [{"early_stopping_rounds": 2}, {"restore_best": True}])
def test_the_error_without_validation_rows_names_the_argument(option, table):
    with pytest.raises(ValueError, match="requires eval_set.*validation_fraction"):
        MasaClassifier(**{**KW, "restore_best": False, **option}).fit(*table)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 5, "auto", float("nan")])
def test_a_share_outside_0_and_1_raises(fraction, table):
    with pytest.raises(ValueError, match="validation_fraction must be a number between 0 and 1"):
        MasaClassifier(**KW, validation_fraction=fraction).fit(*table)


def test_targets_that_cannot_be_split_raise(table):
    X, y = table
    est = MasaClassifier(**KW, validation_fraction=0.9)
    with pytest.raises(ValueError, match="hard class labels"):
        est.fit(X, np.full(120, 0.3))
    with pytest.raises(ValueError, match="leaves 1 row.* to train on, .* 3 classes"):
        est.fit(X[:10], np.arange(10) % 3)


def test_a_share_outside_0_and_1_raises_also_where_no_rows_are_held_out(table):
    est = MasaClassifier(**{**KW, "restore_best": False}, validation_fraction=5)
    with pytest.raises(ValueError, match="validation_fraction must be a number between 0 and 1"):
        est.fit(*table)


def test_a_rare_class_is_held_out_too(table):
    X, _ = table
    y = (np.arange(120) < 4).astype(int)
    est = MasaClassifier(**KW, validation_fraction=0.1, eval_metric="auc")
    for seed in range(5):  # 10% of 4 rows are less than one
        est.set_params(random_state=seed).fit(X, y)
        assert np.isfinite(est.best_score_)


def test_numbers_in_a_list_of_mixed_rows_stay_numbers():
    rng = np.random.default_rng(0)
    rows = [[float(v), "p" if v > 0 else "q"] for v in rng.normal(size=60)]
    est = MasaClassifier(**KW, validation_fraction=0.2).fit(rows, [row[1] for row in rows])
    assert est.preprocessor_.numeric_idx_ == [0] and est.preprocessor_.categorical_idx_ == [1]


def test_a_share_that_nothing_uses_warns(table):
    X, y = table
    est = MasaClassifier(**{**KW, "restore_best": False}, validation_fraction=0.25)
    with pytest.warns(UserWarning, match="fraction.*early_stopping_rounds, restore_best and snap"):
        est.fit(X, y)


def test_few_rows_that_choose_the_epoch_are_named(table):
    X, y = table
    target = -X[:, 1]
    with pytest.warns(UserWarning, match="valid_0 has only 5 rows outside its largest class"):
        MasaClassifier(**KW, validation_fraction=0.25, random_state=0).fit(X, y)
    with pytest.warns(UserWarning, match="valid_0 has only 6 rows: .* Hold out more") as given:
        MasaRegressor(**KW).fit(X[6:], target[6:], eval_set=[(X[:6], target[:6])])
    assert given[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MasaRegressor(**KW).fit(X[10:], target[10:], eval_set=[(X[:10], target[:10])])
        plain = {**KW, "restore_best": False}  # it chooses no epoch
        MasaRegressor(**plain).fit(X, target, eval_set=[(X[:6], target[:6])])
