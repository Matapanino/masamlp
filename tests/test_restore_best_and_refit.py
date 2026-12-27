"""restore_best keeps the best epoch without stopping; refit repeats it on new rows."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from sklearn.base import clone

from masamlp import MasaClassifier, MasaRegressor, make_metric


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


def test_refit_asks_for_forgotten_weights(tmp_path, data):
    """Without a word the new model would be one without weights."""
    x, y, xv, yv = data
    kw, weight = {**_KW, "n_epochs": 2, "restore_best": True}, np.linspace(1, 3, 80)
    model = MasaClassifier(**kw).fit(x, y, weight, eval_set=[(xv, yv)])
    model.save_model(str(tmp_path / "m"))
    for one in (model, MasaClassifier.load_model(str(tmp_path / "m"))):
        with pytest.warns(UserWarning, match="fitted with a sample_weight.* not repeat") as given:
            one.refit(x, y)
        assert len(given) == 1 and given[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = model.refit(x, y, weight)
        MasaClassifier(**kw, class_weight="balanced").fit(x, y, eval_set=[(xv, yv)]).refit(x, y)
    with pytest.warns(UserWarning, match="not repeat"):
        again.set_params(stop_epoch=None, restore_best=True).fit(
            x, y, weight, eval_set=[(xv, yv)]).refit(x, y)


def test_refit_after_loading(tmp_path, data):
    x, y, xv, yv = data
    est = MasaRegressor(**_KW, restore_best=True).fit(x, x[:, 1], eval_set=[(xv, xv[:, 1])])
    est.save_model(str(tmp_path / "m"))
    loaded = MasaRegressor.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(
        loaded.refit(x, x[:, 1]).predict(xv), est.refit(x, x[:, 1]).predict(xv)
    )


@pytest.mark.parametrize("model,params", [("resnet", {"d": 8, "n_blocks": 1}),
                                          ("tabr", {"d_main": 8, "context_size": 4})])
def test_refit_of_one_vectorized_member_trains_as_the_fit_did(data, model, params):
    x, y, xv, yv = data
    kw = {**_KW, "model": model, "model_params": params, "n_epochs": 6}
    est = MasaClassifier(**kw, ens_mode="vectorized", restore_best=True)
    est.fit(x, y, eval_set=[(xv, yv)])
    np.testing.assert_array_equal(est.refit(x, y).predict_proba(xv), est.predict_proba(xv))


def _custom(y, raw):
    return 3 * torch.nn.functional.binary_cross_entropy_with_logits(
        raw[:, 0], y[:, 0], reduction="none"
    )


def test_a_loaded_model_does_not_forget_its_custom_loss(tmp_path, data):
    x, y, xv, yv = data
    est = MasaClassifier(**_KW, objective=_custom, restore_best=True)
    est.fit(x, y, eval_set=[(xv, yv)])
    with pytest.warns(UserWarning, match="objective"):
        est.save_model(str(tmp_path / "a"))
    loaded = MasaClassifier.load_model(str(tmp_path / "a"))
    with pytest.raises(ValueError, match="objective"):
        loaded.refit(x, y)
    with pytest.warns(UserWarning, match="objective"):
        loaded.save_model(str(tmp_path / "b"))
    again = MasaClassifier.load_model(str(tmp_path / "b"))
    with pytest.raises(ValueError, match="objective"):
        again.refit(x, y)
    again.set_params(objective=_custom)
    np.testing.assert_array_equal(
        again.refit(x, y).predict_proba(xv), est.refit(x, y).predict_proba(xv)
    )


def test_a_custom_metric_is_not_needed_to_refit(tmp_path, data):
    x, y, xv, yv = data
    metric = make_metric(lambda t, p: float(np.mean((t - p) ** 2)), name="b", minimize=True)
    est = MasaClassifier(**_KW, eval_metric=metric, restore_best=True)
    est.fit(x, y, eval_set=[(xv, yv)])
    with pytest.warns(UserWarning, match="eval_metric"):
        est.save_model(str(tmp_path / "m"))
    MasaClassifier.load_model(str(tmp_path / "m")).refit(x, y)


def test_refit_keeps_the_automatic_batch_size(tmp_path, data, monkeypatch):
    from masamlp.core.trainer import TrainerConfig

    x, y, xv, yv = data
    monkeypatch.setattr(TrainerConfig, "full_batch_threshold", 100)
    monkeypatch.setattr(TrainerConfig, "default_batch_size", 16)
    monkeypatch.setattr(TrainerConfig.__init__, "__defaults__", tuple(
        {4096: 100, 1024: 16}.get(v, v) if isinstance(v, int) else v
        for v in TrainerConfig.__init__.__defaults__
    ))
    full = np.concatenate([x, xv]), np.concatenate([y, yv])
    kw = {**_KW, "n_epochs": 6, "restore_best": True}
    auto = MasaClassifier(**{**kw, "batch_size": "auto"})

    small = clone(auto).fit(x, y, eval_set=[(xv, yv)])  # 80 rows: one batch per epoch
    small.save_model(str(tmp_path / "m"))
    want = MasaClassifier(**{**kw, "batch_size": None}).fit(x, y, eval_set=[(xv, yv)])
    for est in (small, MasaClassifier.load_model(str(tmp_path / "m"))):
        np.testing.assert_array_equal(
            est.refit(*full).predict_proba(xv), want.refit(*full).predict_proba(xv)
        )
    large = clone(auto).fit(*full, eval_set=[(xv, yv)])  # 160 rows: batches of 16
    want = MasaClassifier(**{**kw, "batch_size": 16}).fit(*full, eval_set=[(xv, yv)])
    np.testing.assert_array_equal(
        large.refit(x, y).predict_proba(xv), want.refit(x, y).predict_proba(xv)
    )


def test_refit_batch_size_counts_the_rows_that_were_trained(data, monkeypatch):
    from masamlp.core.trainer import TrainerConfig

    monkeypatch.setattr(TrainerConfig, "full_batch_threshold", 60)
    x, y, xv, yv = data
    est = MasaClassifier(model="tabr", model_params={"d_main": 8, "context_size": 4}, n_epochs=2,
                         device="cpu", restore_best=True, candidate_budget=40, random_state=0)
    est.fit(x, y, eval_set=[(xv, yv)])
    assert len(x) > 60 and est.batch_size_ is None  # 40 rows were one full batch


def test_refit_keeps_one_batch_that_the_last_row_had_joined(data):
    x, y, xv, yv = data
    est = MasaClassifier(model="resnet", model_params={"d": 8, "n_blocks": 1}, n_epochs=2,
                         device="cpu", restore_best=True, batch_size=len(x) - 1, random_state=0)
    assert est.fit(x, y, eval_set=[(xv, yv)]).batch_size_ is None
    est.set_params(batch_size=len(x) - 2)
    assert est.fit(x, y, eval_set=[(xv, yv)]).batch_size_ == len(x) - 2
    est.set_params(batch_size=len(x) - 1, drop_last=True)  # one batch, but not of all rows
    assert est.fit(x, y, eval_set=[(xv, yv)]).batch_size_ == len(x) - 1


@pytest.mark.parametrize("size", [0, -1])
def test_a_batch_size_without_rows_is_an_error(data, size):
    x, y, *_ = data
    est = MasaClassifier(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=1,
                         device="cpu").fit(x, y)
    with pytest.raises(ValueError, match="eval_batch_size"):
        est.set_params(eval_batch_size=size).predict_proba(x)


@pytest.mark.parametrize("model", ["realmlp", "resnet"])
@pytest.mark.parametrize("batch_size, updates", [(80, 1), (256, 1), ("auto", 1), (40, 4), (64, 3)])
def test_validation_rows_do_not_split_a_full_batch(data, model, batch_size, updates):
    x, y, xv, yv = data
    calls = []
    est = MasaClassifier(model=model, n_epochs=4, batch_size=batch_size, restore_best=True,
                         batch_transform=lambda batch: calls.append(len(batch)) or batch,
                         device="cpu").fit(x, y, eval_set=[(xv, yv)])  # fmt: skip
    calls.clear()
    est.refit(np.concatenate([x, xv]), np.concatenate([y, yv]))
    assert len(calls) == updates * (est.best_iteration_ + 1)
