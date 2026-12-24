"""``ema_debias``: the average covers trained weights only, not the initial ones."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from masamlp import MasaClassifier

RNG = np.random.default_rng(0)
X = RNG.normal(size=(96, 4))
Y = (X[:, 0] > 0).astype(int)
DECAY = 0.9


def fit(ens_mode, **settings):
    seen = []
    model = MasaClassifier(
        **{"model": "realmlp", "model_params": {"hidden_sizes": [8]}, "n_epochs": 6,
           "batch_size": None, "learning_rate": 0.02, "n_ens": 2, "ens_mode": ens_mode,
           "device": "cpu", "random_state": 0, **settings}
    ).fit(X, Y, eval_set=[(X, Y)], callbacks=[
        lambda info: seen.append({m: info.state_dict(m) for m in info.members}) and None])
    return model, seen


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
def test_the_average_is_over_the_weights_after_each_step(ens_mode):
    _, live = fit(ens_mode)
    _, averaged = fit(ens_mode, ema_decay=DECAY, ema_debias=True)
    for member in (0, 1):
        steps = [s[member] for s in live if member in s]
        means = [s[member] for s in averaged if member in s]
        assert len(steps) == len(means) == 6
        for t, mean in enumerate(means):
            share = DECAY ** np.arange(t, -1, -1.0)
            share /= share.sum()
            for name, value in mean.items():
                want = sum(w * s[name].numpy() for w, s in zip(share, steps[: t + 1], strict=True))
                np.testing.assert_allclose(value.numpy(), want, atol=1e-6, err_msg=name)


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
def test_early_epochs_score_better(ens_mode):
    settings = {"ema_decay": 0.999, "batch_size": 16, "n_epochs": 2}
    plain, _ = fit(ens_mode, **settings)
    debiased, _ = fit(ens_mode, ema_debias=True, **settings)

    def first(model):
        return model.evals_result_["valid_0"]["logloss"][0]

    assert first(debiased) < first(plain) - 0.01


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
def test_it_resumes_exactly(tmp_path, ens_mode):
    settings = {"model": "realmlp", "ens_mode": ens_mode, "n_ens": 2, "n_epochs": 4,
                "batch_size": 32, "ema_decay": 0.99, "ema_debias": True, "device": "cpu"}
    whole = MasaClassifier(**settings).fit(X, Y).predict_proba(X)
    MasaClassifier(**settings).fit(
        X, Y, checkpoint_dir=tmp_path, callbacks=[lambda info: info.epoch == 1]
    )
    resumed = MasaClassifier(**settings).fit(X, Y, checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(resumed.predict_proba(X), whole)


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
def test_a_step_skipped_by_the_gradient_scaler_does_not_count(monkeypatch, tmp_path, ens_mode):
    """In fp16, the first steps often overflow until the loss scale has come down."""

    class Overflow(torch.amp.GradScaler):
        def __init__(self, *args, **kwargs):
            super().__init__("cpu", enabled=True)
            self.steps = 0

        def step(self, optimizer, *args, **kwargs):
            self.steps += 1
            if self.steps <= 2:
                optimizer.param_groups[0]["params"][0].grad.fill_(float("inf"))
            return super().step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.amp, "GradScaler", Overflow)
    settings = {"n_ens": 1, "member_params": [{}], "n_epochs": 4, "ema_decay": 0.999}
    _, live = fit(ens_mode, n_ens=1, member_params=[{}], n_epochs=4)
    _, averaged = fit(ens_mode, ema_debias=True, **settings)
    for name, value in averaged[2][0].items():  # the first update: nothing but the new weights
        np.testing.assert_allclose(value, live[2][0][name], atol=1e-6, err_msg=name)


def test_it_needs_an_average():
    with pytest.raises(ValueError, match="ema_debias needs ema_decay"):
        MasaClassifier(ema_debias=True, device="cpu").fit(X, Y)
