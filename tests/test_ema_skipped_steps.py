"""Steps that the gradient scaler skips, which need fp16 and so a stand-in on the CPU."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.core import trainer
from masamlp.core.metrics import NonFiniteError

_KW = dict(model="realmlp", model_params={"hidden_sizes": [4]}, amp=False, device="cpu",
           n_epochs=3, n_threads=1)
_ENS = [{}, {"n_ens": 2, "ens_mode": "vectorized"}]


@pytest.fixture
def data():
    return np.random.default_rng(2).normal(size=(16, 2)), np.arange(16) % 2


def _scale_on_cpu(monkeypatch, overflows=lambda step: False):
    """Scale the loss as in fp16. The gradients of the steps in ``overflows`` are infinite."""

    class InjectInf(torch.amp.GradScaler):
        def __init__(self, *args, **kwargs):
            super().__init__("cpu", enabled=True)
            self.steps = 0

        def step(self, optimizer, *args, **kwargs):
            self.steps += 1
            if overflows(self.steps):
                optimizer.param_groups[0]["params"][0].grad.fill_(float("inf"))
            return super().step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.amp, "GradScaler", InjectInf)


def _infinite_batches(overflows):
    """A ``batch_transform`` for a forward pass that overflows in the steps ``overflows``."""
    steps = []

    def transform(batch):
        steps.append(1)
        return replace(batch, x_num=batch.x_num * float("inf")) if overflows(len(steps)) else batch

    return transform


def test_found_inf_does_not_advance_ema(monkeypatch, data):
    calls = []
    update = trainer._update_ema

    def record(*args):
        calls.append(1)
        update(*args)

    _scale_on_cpu(monkeypatch, lambda step: step == 2)
    monkeypatch.setattr(trainer, "_update_ema", record)
    MasaClassifier(**_KW, ema_decay=.9).fit(*data)
    assert len(calls) == 2


@pytest.mark.parametrize("ens", _ENS)
def test_an_overflow_that_changed_no_weight_does_not_end_the_fit(monkeypatch, data, ens):
    _scale_on_cpu(monkeypatch)
    losses = []
    est = MasaClassifier(**_KW, **ens, batch_size=4,
                         batch_transform=_infinite_batches(lambda step: step == 2))
    est.fit(*data, callbacks=[lambda info: losses.append(info.train_loss[0])])
    assert len(losses) == 3 and np.isfinite(losses).all()
    assert np.isfinite(est.predict_proba(data[0])).all()


@pytest.mark.parametrize("ens", _ENS)
def test_an_epoch_without_any_finite_loss_is_reported(monkeypatch, data, ens):
    _scale_on_cpu(monkeypatch)
    est = MasaClassifier(**_KW, **ens, batch_size=4,
                         batch_transform=_infinite_batches(lambda step: step > 4))
    with pytest.raises(NonFiniteError, match="at epoch 1.*amp=False"):
        est.fit(*data)


@pytest.mark.parametrize("ens", _ENS)
def test_a_fit_without_any_optimizer_step_is_reported(monkeypatch, tmp_path, data, ens):
    _scale_on_cpu(monkeypatch, lambda step: True)
    for _ in range(2):  # the second call finds the finished fit
        with pytest.raises(NonFiniteError, match="every optimizer step.*early_stopping_rounds"):
            MasaClassifier(**_KW, **ens).fit(*data, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("kw", [{}, {"ema_decay": .5}])
def test_an_overflow_leaves_the_statistics_of_batch_normalization_alone(monkeypatch, data, kw):
    _scale_on_cpu(monkeypatch)
    est = MasaClassifier(**{**_KW, **kw, "model": "resnet",
                            "model_params": {"d": 8, "n_blocks": 1}}, batch_size=4,
                         batch_transform=_infinite_batches(lambda step: step == 2))
    assert np.isfinite(est.fit(*data).predict_proba(data[0])).all()


@pytest.mark.parametrize("ens", _ENS)
def test_repeated_overflows_warn_once_and_training_continues(monkeypatch, data, ens):
    # Four steps per epoch. After 16 epochs the 32 skips are still below the threshold.
    _scale_on_cpu(monkeypatch, lambda step: step % 2 == 0 and step <= 66)
    est = MasaClassifier(**{**_KW, "n_epochs": 19}, **ens, batch_size=4)
    losses = []
    with pytest.warns(UserWarning, match=r"float16.*33 of 68 steps.*amp=False") as given:
        est.fit(*data, callbacks=[lambda info: losses.append(info.train_loss[0])])
    assert len(given) == 1
    assert len(losses) == 19 and np.isfinite(losses).all()
    assert np.isfinite(est.predict_proba(data[0])).all()


@pytest.mark.parametrize("ens", _ENS)
def test_initial_overflows_and_one_later_are_quiet(monkeypatch, data, ens):
    _scale_on_cpu(monkeypatch, lambda step: step <= 18 or step == 22)
    est = MasaClassifier(**{**_KW, "n_epochs": 6}, **ens, batch_size=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(*data)
    assert np.isfinite(est.predict_proba(data[0])).all()


@pytest.mark.parametrize("ens", _ENS)
def test_a_scaled_fit_waits_for_the_device_once_per_epoch(monkeypatch, data, ens):
    """Reading the scale after every step would stall a GPU."""
    _scale_on_cpu(monkeypatch)

    def read(self):
        raise AssertionError("a host synchronization")

    monkeypatch.setattr(torch.amp.GradScaler, "get_scale", read)
    est = MasaClassifier(**_KW, **ens, batch_size=4)
    assert np.isfinite(est.fit(*data).predict_proba(data[0])).all()
