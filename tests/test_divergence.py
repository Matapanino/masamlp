"""A training that diverges after a good epoch keeps that one."""

import re

import numpy as np
import pytest
import torch

import masamlp.core.trainer as trainer
from masamlp import CompetingRisks, MasaRegressor, MasaSurvival, cross_fit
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
    with pytest.warns(UserWarning, match=r"members \[1\] diverged at epoch .* is kept") as given:
        model = fitted(**TWO, ens_mode=mode)
    assert len(given) == 1 and given[0].filename == __file__
    first, second = model.best_iterations_
    assert model.diverged_at_[0] is None and second < model.diverged_at_[1] < 29
    at, best = re.search(r"at epoch (\d+).* before, (\d+), is", str(given[0].message)).groups()
    assert (int(at), int(best)) == (model.diverged_at_[1], second)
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
    said = "the training diverged at epoch 4: .* The best epoch before, 3, is kept and takes part"
    with pytest.warns(UserWarning, match=said):
        model = fitted(learning_rate=0.01, ema_decay=ema_decay)
    assert model.best_iteration_ == 3 and len(calls) == 5
    monkeypatch.undo()
    want = fitted(learning_rate=0.01, ema_decay=ema_decay, stop_epoch=4)
    np.testing.assert_allclose(model.predict(X), want.predict(X), rtol=1e-6)


@pytest.mark.parametrize("several", [{"learning_rate": 1.0}, dict(TWO, ens_mode="loop"),
                                     dict(TWO, ens_mode="vectorized")])
def test_the_same_call_ends_the_same_way_from_its_checkpoint(tmp_path, several):
    predictions, ends = [], []
    for _ in range(2):
        model = MasaRegressor(**KW, restore_best=True, **several)
        with pytest.warns(UserWarning, match="is kept"):
            model.fit(X[:150], Y[:150], eval_set=[(X[150:], Y[150:])], checkpoint_dir=tmp_path)
        predictions.append(model.predict(X))
        ends.append(model.diverged_at_)
    np.testing.assert_array_equal(*predictions)
    assert ends[0] == ends[1] and ends[0][-1] is not None
    model.save_model(tmp_path / "saved")
    assert MasaRegressor.load_model(tmp_path / "saved").diverged_at_ == ends[0]


def test_members_of_a_later_group_keep_their_number():
    with pytest.warns(UserWarning, match=r"members \[2\] diverged"):
        model = fitted(n_ens=3, ens_mode="vectorized", ens_chunk_size=2,
                       member_params=[{"learning_rate": lr} for lr in (0.01, 0.01, 1.0)])
    assert [at is not None for at in model.diverged_at_] == [False, False, True]


def test_every_fold_that_diverged_is_named():
    with pytest.warns(UserWarning) as given:
        folds = cross_fit(MasaRegressor(**KW, restore_best=True, learning_rate=1.0), X, Y, cv=3)
    said = sorted(str(w.message)[:28] for w in given if "diverged" in str(w.message))
    assert said == [f"fold {i}: the training diverge" for i in range(3)]
    assert all(est.diverged_at_ != [None] for est in folds.estimators_)


def test_the_cause_that_diverged_is_named():
    y = np.stack([np.arange(1.0, 201), np.tile([0, 1, 2, 1], 50)], axis=1)
    both = CompetingRisks(MasaSurvival(**{**KW, "learning_rate": 300.0}, restore_best=True), [1, 2])
    with pytest.warns(UserWarning, match="for the cause [12]: the training diverged at epoch"):
        both.fit(X[:150], y[:150], eval_set=[(X[150:], y[150:])])


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_a_refit_names_the_members_that_diverged(mode):
    """More rows are more steps, so the best epoch of such a member may come after its end."""
    with pytest.warns(UserWarning, match="is kept"):
        model = fitted(**TWO, ens_mode=mode)
    said = rf"members \[1\] diverged at epoch {model.diverged_at_[1]} of the fit"
    with pytest.warns(UserWarning, match=said) as given:
        model.refit(X[:150], Y[:150])
    assert len(given) == 1 and given[0].filename == __file__


def test_one_loss_scale_for_all_members_cannot_tell_which_one_diverged(monkeypatch):
    """In float16 the first infinite gradient stops the updates of every member."""
    enabled = torch.amp.GradScaler.is_enabled
    monkeypatch.setattr(torch.amp.GradScaler, "is_enabled", lambda self: True)
    with pytest.raises(NonFiniteError, match="non-finite at epoch .* float16 .* ens_mode='loop'"):
        fitted(**TWO, ens_mode="vectorized")
    monkeypatch.setattr(torch.amp.GradScaler, "is_enabled", enabled)
