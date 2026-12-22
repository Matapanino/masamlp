"""restore_best keeps the best epoch without stopping; refit repeats it on new rows."""

from __future__ import annotations

import numpy as np
import pytest

from masamlp import MasaClassifier, MasaRegressor


@pytest.fixture
def data():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(160, 4)).astype("float32")
    y = (x[:, 0] + 0.8 * rng.normal(size=160) > 0).astype(int)
    return x[:80], y[:80], x[80:], y[80:]


_KW = dict(model="realmlp", model_params={"hidden_sizes": [32]}, n_epochs=25, batch_size=16,
           learning_rate=0.05, device="cpu", amp=False, n_threads=1)


@pytest.mark.parametrize("extra", [{}, {"n_ens": 3}, {"n_ens": 3, "ens_mode": "vectorized"},
                                   {"ema_decay": 0.8}])
def test_runs_every_epoch_and_restores_the_best(data, extra):
    x, y, xv, yv = data
    kept = MasaClassifier(**_KW, **extra, restore_best=True).fit(x, y, eval_set=[(xv, yv)])
    patient = MasaClassifier(**_KW, **extra, early_stopping_rounds=25)
    patient.fit(x, y, eval_set=[(xv, yv)])
    for history, best in zip(kept.member_evals_results_, kept.best_iterations_, strict=True):
        scores = history["valid_0"]["logloss"]
        assert len(scores) == 25 and best == int(np.argmin(scores)) < 24
    np.testing.assert_array_equal(kept.predict_proba(xv), patient.predict_proba(xv))


def test_restore_best_needs_an_eval_set(data):
    with pytest.raises(ValueError, match="restore_best"):
        MasaClassifier(**_KW, restore_best=True).fit(*data[:2])


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_refit_trains_each_member_for_its_best_epochs(data, mode):
    x, y, xv, yv = data
    members = [{"learning_rate": 0.05}, {"learning_rate": 0.01, "random_state": 9}]
    est = MasaClassifier(**_KW, n_ens=2, ens_mode=mode, restore_best=True, member_params=members,
                         lr_scheduler="coslog4")
    est.fit(x, y, eval_set=[(xv, yv)])
    before = est.predict_proba(xv)
    full = np.concatenate([x, xv]), np.concatenate([y, yv])
    weight = np.linspace(1, 2, 160)
    again = est.refit(*full, sample_weight=weight)
    assert type(again) is MasaClassifier and again is not est
    want = MasaClassifier(
        **_KW, n_ens=2, ens_mode=mode, lr_scheduler="coslog4",
        member_params=[{**m, "stop_epoch": best + 1}
                       for m, best in zip(members, est.best_iterations_, strict=True)],
    ).fit(*full, sample_weight=weight)
    np.testing.assert_array_equal(again.predict_proba(xv), want.predict_proba(xv))
    np.testing.assert_array_equal(est.predict_proba(xv), before)
    assert len(again.refit(*full).models_) == 2


def test_refit_without_a_selected_epoch(data):
    x, y, xv, yv = data
    est = MasaClassifier(**_KW).fit(x, y, eval_set=[(xv, yv)])
    with pytest.raises(ValueError, match="restore_best"):
        est.refit(x, y)


def test_refit_after_loading(tmp_path, data):
    x, y, xv, yv = data
    est = MasaRegressor(**_KW, restore_best=True).fit(x, x[:, 1], eval_set=[(xv, xv[:, 1])])
    est.save_model(str(tmp_path / "m"))
    loaded = MasaRegressor.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(
        loaded.refit(x, x[:, 1]).predict(xv), est.refit(x, x[:, 1]).predict(xv)
    )
