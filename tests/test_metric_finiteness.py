import numpy as np
import pytest
from sklearn.base import clone

from masamlp import MasaRegressor, RealPackRegressor, make_metric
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
