"""The members of an ensemble read one copy of the training rows per device.

The ``meta`` device stands in for a GPU: a move there makes new tensors, as on a GPU, and
the tensors of two members can still be told apart.
"""

import copy
import types

import numpy as np
import pytest
import torch

import masamlp.core.trainer as trainer_mod
import masamlp.sklearn as sklearn_mod
from masamlp import MasaClassifier, MasaRegressor
from masamlp.core.device import mps_functional
from masamlp.core.metrics import NonFiniteError
from masamlp.core.trainer import TrainResult

CORPUS = {"cand_x_num", "cand_x_cat", "cand_y", "cand_w"}
PARAMS = {"modernnca": {"dim": 4}, "tabr": {"d_main": 4, "context_size": 4},
          "gnn": {"neighbor_heads": 0}}  # fmt: skip
META = torch.device("meta")


def table(n=60):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 3))
    return X, X[:, 0], rng.random(n) + 0.5


def storages(tensors):
    return {t.untyped_storage()._cdata for t in tensors}


def ensemble(name, **params):
    return MasaRegressor(model=name, model_params=PARAMS[name], n_ens=3, n_epochs=1,
                         random_state=0, **{"device": "cpu", **params})  # fmt: skip


@pytest.mark.parametrize("name", ["modernnca", "tabr"])
@pytest.mark.parametrize("budget", [None, 40])
def test_members_train_on_one_copy(name, budget, monkeypatch):
    batches = []

    def move_like_the_trainer(model, objective, train, eval_sets, metrics, config, *_, **__):
        model.to(config.device)
        batches.append(train.to(config.device))
        return TrainResult()

    monkeypatch.setattr(sklearn_mod, "fit_member", move_like_the_trainer)
    X, y, weight = table()
    model = ensemble(name, device=META, candidate_budget=budget).fit(X, y, sample_weight=weight)
    for key in sorted(CORPUS):
        assert len(storages(getattr(net, key) for net in model.models_)) == 1, key
    for key, own in (("x_num", "cand_x_num"), ("x_cat", "cand_x_cat"), ("weight", "cand_w")):
        assert storages(getattr(batch, key) for batch in batches) == storages(
            [getattr(model.model_, own)]
        ), key


@pytest.mark.parametrize("name", sorted(PARAMS))
@pytest.mark.parametrize("loaded", [False, True])
def test_members_move_to_another_device_with_one_copy(name, loaded, monkeypatch, tmp_path):
    X, y, weight = table()
    model = ensemble(name).fit(X, y, sample_weight=weight)
    if loaded:
        model.save_model(tmp_path / "m")
        model = MasaRegressor.load_model(tmp_path / "m")
    other = ensemble(name).fit(X[::-1], y[::-1])  # an ensemble put together by hand
    model.models_ = [*model.models_, other.models_[0]]
    # A prediction and the member's k per row; the meta device holds no numbers.
    monkeypatch.setattr(sklearn_mod, "predict_transformed", lambda *_, **__: np.ones((len(X), 2)))
    model.set_params(device=META).predict(X)
    for key in ("cand_x_num", "cand_y"):
        first, *same, last = (storages([getattr(net, key)]) for net in model.models_)
        assert all(s == first for s in same) and last != first, key


@pytest.mark.skipif(not (torch.cuda.is_available() or mps_functional()), reason="needs a GPU")
@pytest.mark.parametrize("name", sorted(PARAMS))
def test_one_copy_on_a_gpu_and_the_same_predictions(name, tmp_path):
    X, y, weight = table()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model = ensemble(name, device=device).fit(X, y > 0, sample_weight=weight)
    new = X[:, ::-1]  # the distance of a row to itself is mostly rounding
    pred = model.predict(new)
    model.save_model(tmp_path / "m")
    loaded = MasaRegressor.load_model(tmp_path / "m").set_params(device=device)
    np.testing.assert_allclose(loaded.predict(new), pred, atol=1e-5)
    for est in (model, loaded):
        for key in ("cand_x_num", "cand_y"):
            assert len(storages(getattr(net, key) for net in est.models_)) == 1
            assert getattr(est.model_, key).device.type == device.type


@pytest.mark.parametrize("name", sorted(PARAMS))
def test_a_member_that_diverges_gets_its_weights_back_without_a_copy_of_the_rows(
    name, monkeypatch
):
    X, y, weight = table()
    copied, start = [], []

    def deepcopy(value):
        copied.append(set(value))
        return copy.deepcopy(value)

    def diverge(self, model, *_, **__):
        start.append({k: v.clone() for k, v in model.state_dict().items()})
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(torch.nan)
        raise NonFiniteError("diverged")

    model = MasaClassifier(model=name, model_params=PARAMS[name], n_epochs=1, device="cpu")
    net = model.fit(X, y > 0, sample_weight=weight).model_
    before = model.predict_proba(X)
    monkeypatch.setattr(trainer_mod, "copy", types.SimpleNamespace(deepcopy=deepcopy))
    monkeypatch.setattr(trainer_mod.Trainer, "fit", diverge)
    assert trainer_mod.fit_member(net, tolerate_divergence=True).diverged
    assert len(copied) == 1 and copied[0] == set(net.state_dict()) - CORPUS
    for key, value in net.state_dict().items():
        assert torch.equal(value, start[0][key]), key
    np.testing.assert_allclose(model.predict_proba(X), before, atol=1e-6)
