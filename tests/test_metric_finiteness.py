import warnings

import numpy as np
import pytest
from sklearn.base import clone

from masamlp import MasaClassifier, MasaRegressor, RealPackRegressor, make_metric
from masamlp.core.metrics import AUC
from masamlp.core.trainer import EarlyStopper


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_auc_rejects_nonfinite_predictions(bad):
    with pytest.raises(ValueError, match="finite"):
        AUC()(np.array([0, 1]), np.array([0.2, bad]))


def test_stopper_counts_nonfinite_scores_as_no_improvement():
    stopper = EarlyStopper(2, minimize=False)
    assert [stopper.update(v, e) for e, v in enumerate([np.nan, 0.5, np.inf])] == [
        False, True, False]
    assert (stopper.best_epoch, stopper.best_value, stopper.should_stop) == (1, 0.5, False)
    stopper.update(np.nan, 3)
    assert stopper.should_stop


def _data():
    x = np.random.default_rng(0).normal(size=(60, 3)).astype("float32")
    return x, x[:, 0]


_KW = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=6, device="cpu",
           n_threads=1, n_ens=2)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_a_score_that_is_undefined_at_first_does_not_stop_training(mode):
    x, y = _data()

    def correlation(y_true, pred):  # undefined while the predictions are constant
        return float(np.corrcoef(y_true, pred)[0, 1]) if np.ptp(pred) > 0 else np.nan

    metric = make_metric(correlation, name="corr", minimize=False)
    # coslog4 starts at learning rate 0, so epoch 0 predicts a constant.
    est = MasaRegressor(**_KW, ens_mode=mode, eval_metric=metric, early_stopping_rounds=3,
                        lr_scheduler="coslog4", batch_size=None, learning_rate=0.05)
    est.fit(x, y, eval_set=[(x, y)])
    assert np.isnan(est.evals_result_["valid_0"]["corr"][0])
    assert est.best_iteration_ > 0 and np.isfinite(est.best_score_)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_a_score_that_is_never_finite(mode):
    x, y = _data()

    def odd_member_fails(y_true, pred):
        return np.nan if pred.std() < 0.05 else float(np.mean((y_true - pred) ** 2))

    metric = make_metric(odd_member_fails, name="m", minimize=True)
    members = [{"learning_rate": 0.05}, {"learning_rate": 1e-9}]
    est = MasaRegressor(**_KW, ens_mode=mode, eval_metric=metric, early_stopping_rounds=6,
                        member_params=members)
    with pytest.raises(ValueError, match="never finite"):
        est.fit(x, y, eval_set=[(x, y)])
    pack = RealPackRegressor(clone(est).set_params(n_ens=1, member_params=None), n_members=2,
                             top_k=1, member_params=members).fit(x, y, eval_set=(x, y))
    assert pack.selected_indices_ == [0]
    assert [r["diverged"] for r in pack.selection_records_] == [False, True]


def _auc_warnings(caught):
    return [str(w.message) for w in caught if "'auc' is undefined" in str(w.message)]


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
@pytest.mark.parametrize("n_classes", [2, 3])
def test_auc_of_a_monitoring_set_with_one_class_is_nan(mode, n_classes):
    x = _data()[0]
    y = np.arange(len(x)) % n_classes
    est = MasaClassifier(**_KW, ens_mode=mode, eval_metric=["auc", "multi_logloss"],
                         early_stopping_rounds=3)
    one, other = (x[y == 1], y[y == 1]), (x[y == 0], y[y == 0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        est.fit(x, y, eval_set=[(x, y), one, other])
    # One for each of the two sets, however many epochs and members there are.
    assert [text.split(" on ")[1][:7] for text in _auc_warnings(caught)] == ["valid_1", "valid_2"]
    for history in est.member_evals_results_:
        assert np.isfinite(history["valid_0"]["auc"]).all()
        assert np.isnan(history["valid_1"]["auc"]).all()
        assert np.isnan(history["valid_2"]["auc"]).all()
        assert np.isfinite(history["valid_1"]["multi_logloss"]).all()
    assert np.isfinite(est.best_scores_).all()


def test_early_stopping_on_an_undefined_auc_is_an_error_before_training():
    x = _data()[0]
    y = np.arange(len(x)) % 2
    epochs = []
    est = MasaClassifier(**_KW, eval_metric=["auc", "logloss"])
    single = [(x[y == 1], y[y == 1]), (x, y)]
    for option in ({"early_stopping_rounds": 3}, {"restore_best": True}):
        with pytest.raises(ValueError, match="'auc' is undefined on valid_0.*single class"):
            clone(est).set_params(**option).fit(
                x, y, eval_set=single, callbacks=[lambda info: epochs.append(info.epoch)]
            )
    assert not epochs
    with pytest.warns(UserWarning, match="'auc' is undefined on valid_0"):
        est.fit(x, y, eval_set=single)  # nothing depends on the score
    assert est.best_iteration_ is None
    # Any other metric may select the epoch on such a set.
    with pytest.warns(UserWarning, match="'auc' is undefined on valid_0"):
        est.set_params(eval_metric=["logloss", "auc"], restore_best=True)
        est.fit(x, y, eval_set=single)
    assert np.isfinite(est.best_score_)
