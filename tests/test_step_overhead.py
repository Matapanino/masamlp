"""Per-step and per-epoch overhead: same results, fewer host syncs and kernels."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from masamlp.classifier import MasaClassifier
from masamlp.core import ensemble, trainer
from masamlp.core.metrics import get_metric
from masamlp.core.objectives import (
    BinaryLogistic,
    MulticlassSoftmax,
    SquaredError,
    make_objective,
)
from masamlp.core.trainer import weighted_loss

_GRN = dict(
    model="grn",
    model_params={"d": 16, "d_hidden": 16, "n_blocks": 1},
    n_epochs=3,
    batch_size=32,
    device="cpu",
    random_state=0,
)


# ------------------------------------------------------------------ #
# Zero-weight guard
# ------------------------------------------------------------------ #
@pytest.mark.parametrize("ens", [{}, {"n_ens": 2, "ens_mode": "vectorized"}])
def test_positive_weights_need_no_per_batch_check(monkeypatch, clf_data, ens):
    X, y, _, _ = clf_data
    calls = 0
    real_any = torch.any

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_any(*args, **kwargs)

    monkeypatch.setattr(torch, "any", counting)
    weight = np.linspace(0.5, 1.5, len(y))
    MasaClassifier(**_GRN, **ens).fit(X, y, sample_weight=weight)
    # One check per fit is fine; one per minibatch is a device sync per step.
    assert calls <= 1


# ------------------------------------------------------------------ #
# Vectorized member losses
# ------------------------------------------------------------------ #
def _reference(objective, y, raw, weight):
    return torch.stack([weighted_loss(objective, y, r, weight) for r in raw])


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_member_losses_match_the_member_loop(task, weighted):
    torch.manual_seed(0)
    k, n = 5, 33
    out, objective, y = {
        "binary": (1, BinaryLogistic(0.1), torch.randint(0, 2, (n,)).float()),
        "multiclass": (4, MulticlassSoftmax(4, 0.1), torch.randint(0, 4, (n,))),
        "regression": (2, SquaredError(), torch.randn(n, 2)),
    }[task]
    weight = torch.rand(n) if weighted else None
    raw = torch.randn(k, n, out)
    a, b = raw.clone().requires_grad_(), raw.clone().requires_grad_()
    got, want = ensemble.member_losses(objective, y, a, weight), _reference(objective, y, b, weight)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-7)
    got.sum().backward()
    want.sum().backward()
    torch.testing.assert_close(a.grad, b.grad, rtol=1e-6, atol=1e-8)


def test_member_losses_call_builtin_objectives_once(monkeypatch):
    calls = []
    real = BinaryLogistic.per_sample_loss
    monkeypatch.setattr(
        BinaryLogistic, "per_sample_loss",
        lambda self, y, raw: calls.append(len(raw)) or real(self, y, raw),
    )
    ensemble.member_losses(BinaryLogistic(), torch.ones(8), torch.randn(6, 8, 1), None)
    assert calls == [48]


def test_member_losses_keep_custom_objectives_per_member():
    # A custom loss may couple the rows of a batch (ranking losses), so rows
    # of different members must never reach it together.
    seen = []

    def coupled(y, raw):
        seen.append(len(raw))
        return (raw[:, 0] - raw[:, 0].mean() - y[:, 0]) ** 2

    raw, y = torch.randn(3, 8, 1), torch.randn(8, 1)
    objective = make_objective(coupled)
    got = ensemble.member_losses(objective, y, raw, None)
    assert seen == [8, 8, 8]
    torch.testing.assert_close(got, _reference(objective, y, raw, None))


def test_member_losses_support_inner_ensembles():
    raw, y = torch.randn(3, 8, 4, 1), torch.randint(0, 2, (8,)).float()
    got = ensemble.member_losses(BinaryLogistic(), y, raw, None)
    torch.testing.assert_close(got, _reference(BinaryLogistic(), y, raw, None))


# ------------------------------------------------------------------ #
# EMA
# ------------------------------------------------------------------ #
def test_ema_update_matches_the_per_parameter_formula():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))
    ema = {name: torch.randn_like(p) for name, p in model.named_parameters()}
    want = {
        name: ema[name].clone().mul_(0.9).add_(p.detach(), alpha=1.0 - 0.9)
        for name, p in model.named_parameters()
    }
    trainer._update_ema(model, ema, 0.9)
    for name in want:
        assert torch.equal(ema[name], want[name])


# ------------------------------------------------------------------ #
# AUC
# ------------------------------------------------------------------ #
def _reference_auc(y_true, y_pred):
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = len(y_true) - n_pos
    _, inverse, counts = np.unique(y_pred, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - counts + (counts + 1) / 2.0
    u = avg_rank[inverse][pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("decimals", [1, 3, 9])
def test_auc_is_exactly_the_rank_sum_value(rng, dtype, decimals):
    y = (rng.random(5001) < 0.2).astype(np.int64)
    pred = np.round(rng.random(5001) + 0.3 * y, decimals).astype(dtype)
    assert get_metric("auc")(y, pred) == _reference_auc(y, pred)


# ------------------------------------------------------------------ #
# Vectorized schedules and checkpoints
# ------------------------------------------------------------------ #
def test_vectorized_best_epoch_is_restored_for_every_member(clf_data):
    X, y, X_val, y_val = clf_data
    params = {**_GRN, "n_epochs": 12, "learning_rate": 0.03}
    clf = MasaClassifier(**params, n_ens=3, ens_mode="vectorized", early_stopping_rounds=20)
    captured = []
    real = ensemble.fit_vectorized
    try:
        ensemble.fit_vectorized = lambda *a, **k: captured.extend(real(*a, **k)) or captured
        clf.fit(X, y, eval_set=[(X_val, y_val)])
    finally:
        ensemble.fit_vectorized = real
    proba = clf.predict_proba_members(X_val)[:, :, 1]
    metric = get_metric("logloss")
    for j, result in enumerate(captured):
        history = result.evals_result["valid_0"]["logloss"]
        assert result.best_iteration == int(np.argmin(history))
        assert metric(y_val, proba[:, j]) == pytest.approx(min(history), abs=1e-6)


# ------------------------------------------------------------------ #
# EMA swaps and the best epoch's weights
# ------------------------------------------------------------------ #
def test_ema_weights_are_swapped_in_only_for_somebody_to_look_at(monkeypatch, clf_data):
    X, y, X_val, y_val = clf_data
    swaps = []
    real = trainer._swap_in_params
    monkeypatch.setattr(
        trainer, "_swap_in_params", lambda *args: swaps.append(1) or real(*args)
    )
    plain = MasaClassifier(**_GRN, ema_decay=0.9).fit(X, y)
    assert len(swaps) == 1  # the final weights
    swaps.clear()
    watched = MasaClassifier(**_GRN, ema_decay=0.9).fit(X, y, callbacks=[lambda info: None])
    assert len(swaps) == 2 * 3 + 1
    np.testing.assert_array_equal(plain.predict_proba(X_val), watched.predict_proba(X_val))
    swaps.clear()
    MasaClassifier(**_GRN, ema_decay=0.9).fit(X, y, eval_set=[(X_val, y_val)])
    assert len(swaps) == 2 * 3 + 1


def test_the_best_epoch_stays_on_the_device(monkeypatch, clf_data):
    X, y, X_val, y_val = clf_data
    to_host = []
    real = torch.Tensor.to

    def recording(self, *args, **kwargs):
        if kwargs.get("copy"):
            to_host.append(args)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", recording)
    est = MasaClassifier(**_GRN, early_stopping_rounds=9).fit(X, y, eval_set=[(X_val, y_val)])
    assert est.best_iteration_ is not None
    assert not to_host  # a host copy per parameter waits for the device each time
