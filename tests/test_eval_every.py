"""``eval_every``: score, select and stop only every k-th epoch and at the last one."""

import numpy as np
import pytest

from masamlp import MasaRegressor, make_metric

_KW = dict(
    model="realmlp", model_params={"hidden_sizes": [8]}, batch_size=16, learning_rate=0.02,
    eval_metric="rmse", device="cpu", n_threads=1, random_state=0, n_ens=2, ema_decay=0.5,
)
MODES = ["loop", "vectorized"]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 3))
    y = x[:, 0] + rng.normal(size=120)  # noisy enough to overfit
    return x[:60], y[:60], x[60:], y[60:]


def _fit(data, mode, callbacks=None, checkpoint_dir=None, **change):
    x, y, xv, yv = data
    est = MasaRegressor(**{**_KW, "ens_mode": mode, **change})
    return est.fit(
        x, y, eval_set=[(xv, yv)], callbacks=callbacks, checkpoint_dir=checkpoint_dir
    )


def _histories(est):
    return [result["valid_0"]["rmse"] for result in est.member_evals_results_]


@pytest.mark.parametrize("mode", MODES)
def test_the_scores_are_those_of_the_same_epochs(data, mode):
    every, third = _fit(data, mode, n_epochs=9), _fit(data, mode, n_epochs=9, eval_every=3)
    for full, thin in zip(_histories(every), _histories(third), strict=True):
        assert thin == [full[0], full[3], full[6], full[8]]
    # Nothing was selected, so both end with the same weights.
    np.testing.assert_array_equal(every.predict_members(data[2]), third.predict_members(data[2]))


@pytest.mark.parametrize("mode", MODES)
def test_the_best_evaluated_epoch_is_kept(data, mode):
    est = _fit(data, mode, n_epochs=12, eval_every=5, restore_best=True)
    for best, score, history, pred in zip(
        est.best_iterations_, est.best_scores_, _histories(est),
        est.predict_members(data[2]).T, strict=True,
    ):
        assert best == [0, 5, 10, 11][int(np.argmin(history))]
        assert score == min(history)
        assert np.sqrt(np.mean((pred - data[3]) ** 2)) == pytest.approx(score, rel=1e-5)


def test_the_members_can_share_the_best_evaluated_epoch(data):
    settings = dict(n_epochs=12, restore_best=True, epoch_selection="ensemble")
    est = _fit(data, "vectorized", eval_every=5, **settings)
    assert est.best_iterations_[0] == est.best_iterations_[1]
    assert est.best_iterations_[0] in (0, 5, 10, 11)
    mean = est.predict(data[2])
    assert est.best_scores_[0] == pytest.approx(np.sqrt(np.mean((mean - data[3]) ** 2)), rel=1e-5)


@pytest.mark.parametrize("mode", MODES)
def test_patience_counts_epochs_not_evaluations(data, mode):
    worse = iter(range(100))
    metric = make_metric(lambda y, p: float(next(worse)), minimize=True, name="worse")
    seen = []
    _fit(data, mode, n_epochs=30, eval_every=4, early_stopping_rounds=6, eval_metric=metric,
         callbacks=[lambda info: seen.append(info.epoch)])
    # Epoch 0 is the best; epoch 8 is the first evaluated one at least 6 later.
    assert max(seen) == 8


@pytest.mark.parametrize("mode", MODES)
def test_an_epoch_at_which_a_callback_stops_is_the_last_one(data, mode):
    full = _fit(data, mode, n_epochs=9)

    def stop(info):
        if info.epoch == 5:
            info.stop()

    est = _fit(data, mode, [stop], n_epochs=9, eval_every=4)
    for history, thin in zip(_histories(full), _histories(est), strict=True):
        assert thin == [history[0], history[4], history[5]]


def test_vectorized_members_are_scored_at_their_own_last_epoch(data):
    members = [{"stop_epoch": 6}, {"stop_epoch": 9}]
    full = _fit(data, "vectorized", n_epochs=9, member_params=members)
    est = _fit(data, "vectorized", n_epochs=9, member_params=members, eval_every=4)
    (a, b), (thin_a, thin_b) = _histories(full), _histories(est)
    assert thin_a == [a[0], a[4], a[5]]
    assert thin_b == [b[0], b[4], b[8]]
    np.testing.assert_array_equal(full.predict_members(data[2]), est.predict_members(data[2]))


@pytest.mark.parametrize("mode", MODES)
def test_verbose_prints_scores_only_when_there_are_new_ones(data, mode, capsys):
    _fit(data, mode, n_epochs=4, eval_every=2, verbose=1)
    lines = [line for line in capsys.readouterr().out.splitlines() if "train_loss" in line]
    assert ["rmse" in line for line in lines] == [True, False, True, True] * (
        2 if mode == "loop" else 1
    )


@pytest.mark.parametrize("mode", MODES)
def test_an_interrupted_fit_continues_to_the_same_result(data, mode, tmp_path):
    settings = dict(n_epochs=12, eval_every=5, early_stopping_rounds=8)
    whole = _fit(data, mode, **settings)

    def crash(info):
        if info.epoch == 7:
            raise RuntimeError("power cut")

    with pytest.raises(RuntimeError, match="power cut"):
        _fit(data, mode, [crash], tmp_path, **settings)
    est = _fit(data, mode, [lambda info: None], tmp_path, **settings)
    assert _histories(est) == _histories(whole)
    np.testing.assert_array_equal(whole.predict_members(data[2]), est.predict_members(data[2]))


@pytest.mark.parametrize("mode", MODES)
def test_a_fit_that_goes_on_after_a_stop_forgets_the_score_of_the_stop(data, mode, tmp_path):
    settings = dict(n_epochs=12, eval_every=5, restore_best=True)
    whole = _fit(data, mode, **settings)

    def halt(info):
        if info.epoch == 7:
            info.stop()

    halted = _fit(data, mode, [halt], tmp_path, **settings)
    assert [len(history) for history in _histories(halted)] == [3, 3]  # epochs 0, 5 and 7
    est = _fit(data, mode, [lambda info: None], tmp_path, **settings)
    assert _histories(est) == _histories(whole)
    np.testing.assert_array_equal(whole.predict_members(data[2]), est.predict_members(data[2]))


@pytest.mark.parametrize("value", [0, -1, 2.5, None])
def test_eval_every_must_be_a_positive_int(data, value):
    with pytest.raises(ValueError, match="eval_every must be a positive int"):
        _fit(data, "loop", n_epochs=1, eval_every=value)
