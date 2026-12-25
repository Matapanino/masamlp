"""A training that diverges after a good epoch keeps that one."""

import numpy as np
import pytest

import masamlp.core.trainer as trainer
from masamlp import MasaRegressor
from masamlp.core.metrics import NonFiniteError

RNG = np.random.default_rng(0)
X = RNG.normal(size=(200, 4)).astype(np.float32)
Y = X[:, 0] * 2 + RNG.normal(size=200) * 0.1
KW = dict(
    model="realmlp", model_params={"hidden_sizes": [8]}, optimizer="sgd", n_epochs=30,
    batch_size=None, random_state=0,
)
TWO = dict(n_ens=2, member_params=[{"learning_rate": 0.01}, {"learning_rate": 1.0}])


def fitted(**kwargs):
    model = MasaRegressor(**{**KW, "restore_best": True, **kwargs})
    return model.fit(X[:150], Y[:150], eval_set=[(X[150:], Y[150:])])


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_the_other_members_are_not_lost(mode):
    with pytest.warns(UserWarning, match="non-finite at epoch .* best epoch.* kept") as given:
        model = fitted(**TWO, ens_mode=mode)
    assert len(given) == 1 and given[0].filename == __file__
    first, second = model.best_iterations_
    histories = [scores["valid_0"]["rmse"] for scores in model.member_evals_results_]
    assert first == 29 and len(histories[0]) == 30
    assert second == np.argmin(histories[1]) and len(histories[1]) < 29
    # The member that ended predicts with its best epoch, the other one as without it.
    member = model.predict_members(X[150:])[:, 1]
    rmse = np.sqrt(np.mean((member - Y[150:]) ** 2))
    assert rmse == pytest.approx(histories[1][second], rel=1e-5)
    alone = fitted(learning_rate=0.01, ens_mode="loop")
    np.testing.assert_allclose(model.predict_members(X)[:, 0], alone.predict(X), atol=1e-4)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_without_a_best_epoch_there_is_no_model(mode):
    with pytest.raises(NonFiniteError, match="non-finite at epoch"):
        MasaRegressor(**KW, **TWO, ens_mode=mode).fit(X, Y)
    with pytest.raises(NonFiniteError, match="non-finite at epoch 0"):
        fitted(ens_mode=mode, learning_rate=1e30, n_ens=2, batch_size=16)


def test_members_that_share_an_epoch_need_all_of_them():
    with pytest.raises(NonFiniteError, match="non-finite at epoch"):
        fitted(**TWO, ens_mode="vectorized", epoch_selection="ensemble")


@pytest.mark.parametrize("ema_decay", [None, 0.5])
def test_predictions_that_are_not_finite_end_the_training_too(monkeypatch, ema_decay):
    predict, calls = trainer.predict_transformed, []

    def breaks(*args, **kwargs):
        calls.append(1)
        return predict(*args, **kwargs) * (np.nan if len(calls) == 5 else 1.0)

    monkeypatch.setattr(trainer, "predict_transformed", breaks)
    said = "predictions must be finite.* ended at epoch 4, and its best epoch before, 3, is kept"
    with pytest.warns(UserWarning, match=said):
        model = fitted(learning_rate=0.01, ema_decay=ema_decay)
    assert model.best_iteration_ == 3 and len(calls) == 5
    monkeypatch.undo()
    want = fitted(learning_rate=0.01, ema_decay=ema_decay, stop_epoch=4)
    np.testing.assert_allclose(model.predict(X), want.predict(X), rtol=1e-6)


def test_the_same_call_ends_the_same_way_from_its_checkpoint(tmp_path):
    predictions = []
    for _ in range(2):
        model = MasaRegressor(**KW, restore_best=True, learning_rate=1.0)
        with pytest.warns(UserWarning, match="is kept"):
            model.fit(X[:150], Y[:150], eval_set=[(X[150:], Y[150:])], checkpoint_dir=tmp_path)
        predictions.append(model.predict(X))
    np.testing.assert_array_equal(*predictions)
