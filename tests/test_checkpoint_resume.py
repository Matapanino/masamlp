"""fit(checkpoint_dir=...): an interrupted fit continues to the same model."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor, RealPackClassifier, make_metric


@pytest.fixture
def data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(120, 4)).astype("float32")
    y = (x[:, 0] - x[:, 1] + 0.5 * rng.normal(size=120) > 0).astype(int)
    return x[:80], y[:80], x[80:], y[80:]


@pytest.fixture(autouse=True)
def save_every_epoch(monkeypatch):
    monkeypatch.setattr("masamlp.core.checkpoint.MAX_SAVE_SHARE", float("inf"))


class _Interrupt(BaseException):
    """Like KeyboardInterrupt or a lost machine: nothing may catch it."""


def _metric(stop_at=None):
    calls = {"n": 0}

    def brier(y_true, p):
        calls["n"] += 1
        if stop_at is not None and calls["n"] > stop_at:
            raise _Interrupt
        return float(np.mean((y_true - p) ** 2))

    return make_metric(brier, name="brier", minimize=True), calls


_KW = dict(model="realmlp", model_params={"hidden_sizes": [16, 16], "dropout": 0.2}, n_epochs=8,
           batch_size=32, learning_rate=0.03, device="cpu", amp=False, n_threads=1)

CASES = {
    "plain": {},
    "ema-schedules": dict(ema_decay=0.8, lr_scheduler="coslog4", weight_decay=0.02,
                          weight_decay_schedule="flat_cos", label_smoothing=0.1,
                          label_smoothing_schedule="coslog4"),
    "cosine-patience": dict(lr_scheduler="cosine", early_stopping_rounds=3),
    "batchnorm": dict(model="resnet", model_params={"d": 8, "n_blocks": 1}, restore_best=True),
    "retrieval": dict(model="tabr", model_params={"d_main": 8, "context_size": 4}),
    "schedulefree": dict(optimizer="schedulefree_adamw"),
    "muon": dict(optimizer="muon"),
    "members": dict(n_ens=3, restore_best=True),
    "vectorized": dict(n_ens=3, ens_mode="vectorized", ema_decay=0.8, early_stopping_rounds=4),
    "vectorized-mixed": dict(
        n_ens=3, ens_mode="vectorized", restore_best=True, grad_clip=1.0,
        member_params=[{"learning_rate": 0.01}, {"stop_epoch": 4},
                       {"model_params": {"hidden_sizes": [8]}}],
    ),
    "vectorized-muon": dict(n_ens=2, ens_mode="vectorized", optimizer="muon"),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("progress", [0.0, 0.6])
def test_resumed_fit_equals_an_uninterrupted_one(tmp_path, data, name, progress):
    if name == "schedulefree":
        pytest.importorskip("schedulefree")
    if name.endswith("muon") and not hasattr(torch.optim, "Muon"):
        pytest.skip("needs torch.optim.Muon")
    x, y, xv, yv = data
    kw = {**_KW, **CASES[name]}

    def fit(stop_at=None, folder=None):
        metric, calls = _metric(stop_at)
        est = MasaClassifier(**kw, eval_metric=metric)
        est.fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=folder)
        return est, calls["n"]

    whole, n_calls = fit()
    folder = tmp_path / "run"
    with pytest.raises(_Interrupt):
        fit(max(1, int(progress * n_calls)), folder)
    resumed, n_resumed = fit(None, folder)
    np.testing.assert_array_equal(resumed.predict_proba(xv), whole.predict_proba(xv))
    assert resumed.member_evals_results_ == whole.member_evals_results_
    assert resumed.best_iterations_ == whole.best_iterations_
    if progress:
        assert n_resumed < 0.6 * n_calls  # it continued rather than starting over
    again, n_again = fit(None, folder)  # a finished fit is only loaded
    assert n_again == 0
    np.testing.assert_array_equal(again.predict_proba(xv), whole.predict_proba(xv))


def test_another_fit_does_not_reuse_the_folder(tmp_path, data):
    x, y, xv, yv = data
    est = MasaRegressor(**_KW).fit(x, x[:, 0], checkpoint_dir=tmp_path)
    for other, target in [
        (MasaRegressor(**{**_KW, "learning_rate": 0.01}), x[:, 0]),
        (MasaRegressor(**_KW), x[:, 1]),
        (MasaRegressor(**{**_KW, "model_params": {"hidden_sizes": [8]}}), x[:, 0]),
    ]:
        with pytest.raises(ValueError, match="another fit"):
            other.fit(x, target, checkpoint_dir=tmp_path)
    # Settings that do not change the model may differ.
    same = MasaRegressor(**{**_KW, "verbose": 0, "eval_batch_size": 16})
    same.fit(x, x[:, 0], checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(same.predict(xv), est.predict(xv))


def test_a_truncated_file_never_replaces_a_good_one(tmp_path, data, monkeypatch):
    x, y, xv, yv = data
    whole = MasaClassifier(**_KW).fit(x, y)
    real, calls = torch.save, {"n": 0}

    def dies_while_writing(obj, f, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            with open(f, "wb") as out:
                out.write(b"partial")
            raise _Interrupt
        return real(obj, f, *args, **kwargs)

    monkeypatch.setattr(torch, "save", dies_while_writing)
    with pytest.raises(_Interrupt):
        MasaClassifier(**_KW).fit(x, y, checkpoint_dir=tmp_path)
    monkeypatch.setattr(torch, "save", real)
    resumed = MasaClassifier(**_KW).fit(x, y, checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(resumed.predict_proba(xv), whole.predict_proba(xv))


def test_realpack_resumes_search_and_refit(tmp_path, data):
    x, y, xv, yv = data
    members = [{"learning_rate": r} for r in (0.01, 0.03, 0.05)]

    def pack(metric):
        est = MasaClassifier(**_KW, ens_mode="vectorized", eval_metric=metric)
        return RealPackClassifier(est, n_members=3, top_k=2, member_params=members)

    whole = pack(_metric()[0]).fit(x, y, eval_set=(xv, yv))
    with pytest.raises(_Interrupt):
        pack(_metric(10)[0]).fit(x, y, eval_set=(xv, yv), checkpoint_dir=tmp_path / "search")
    resumed = pack(_metric()[0]).fit(x, y, eval_set=(xv, yv), checkpoint_dir=tmp_path / "search")
    assert resumed.selected_indices_ == whole.selected_indices_
    np.testing.assert_array_equal(resumed.predict_proba(xv), whole.predict_proba(xv))
    final = resumed.refit(x, y, checkpoint_dir=tmp_path / "final")
    np.testing.assert_array_equal(final.predict_proba(xv), whole.refit(x, y).predict_proba(xv))


def test_saving_is_rationed(tmp_path, monkeypatch):
    from masamlp.core import checkpoint

    clock = iter([0.0, 2.0, 41.9, 42.0])
    monkeypatch.setattr(checkpoint, "MAX_SAVE_SHARE", 0.05)
    monkeypatch.setattr(checkpoint.time, "monotonic", lambda: next(clock))
    file = checkpoint.FitCheckpoint(tmp_path / "a.pt", "x")
    file.save({"epochs": 1})  # takes 2 s, so the next one waits for 40 s
    assert not file.due() and file.due()
