"""snapshots mixes the predictions after several epochs of one fit, with weights chosen on
valid_0; early_stopping_rounds="cycle" stops after a cycle without a better epoch."""

from __future__ import annotations

import contextlib
import copy
import functools
import itertools
import json
import os
import pickle
import threading
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

import masamlp.core.ensemble as ensemble_mod
import masamlp.core.snapshots as snapshots_mod
import masamlp.sklearn as sklearn_mod
from masamlp import MasaClassifier, MasaRegressor, RealPackClassifier, make_metric
from masamlp.core.metrics import evaluate_metric
from masamlp.core.objectives import apply_transform
from masamlp.core.parallel import predict_members_grouped
from masamlp.core.schedules import cycle_ends
from masamlp.core.snapshots import EpochWeights, choose_weights, copy_network
from masamlp.data.dataset import TabularData
from masamlp.generative import field_log_likelihood, sample
from masamlp.models import _MODEL_REGISTRY, register_model
from masamlp.models.grn import GRNNet
from masamlp.models.realmlp import RealMLPNet

# The rate of coslog4 is lowest after epochs 2, 5 and 11 of 24.
_KW = dict(model="realmlp", model_params={"hidden_sizes": [16]}, n_epochs=24, batch_size=32,
           learning_rate=0.1, lr_scheduler="coslog4", device="cpu", amp=False, n_threads=1)
_CYCLES = (2, 5, 11, 24)
# cdist takes the root of a difference of squares: next to a training row, the last bit of a
# matrix product, which depends on where a tensor lies in memory, moves a prediction by 1e-5.
_NEAR = 1e-4
_RETRIEVAL = {
    "tabr": {"d_main": 8, "context_size": 4},
    "modernnca": {"dim": 8, "d_block": 8, "n_blocks": 1},
    "gnn": {"trunk_params": {"hidden_sizes": [8]}, "key_columns": {"force": ["3"]}},
}


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(240, 4)).astype("float32")
    x[:, 3] = np.round(2 * x[:, 3])  # repeated values, which connect the rows of a gnn
    y = (x[:, 0] - x[:, 1] + 1.5 * rng.normal(size=240) > 0).astype(int)
    return x[:120], y[:120], x[120:], y[120:]


@pytest.fixture
def numbers(data):
    x, _, xv, _ = data
    rng = np.random.default_rng(2)
    return tuple(
        part for table in (x, xv)
        for part in (table, 50 + 9 * table[:, 0] * table[:, 1] + 9 * rng.normal(size=120))
    )


@pytest.fixture
def three_epochs(monkeypatch):
    """The best one, the first and the last count alike, for tests of what their networks do.
    How many the real choice takes can depend on the last bits of the training."""
    def choose(preds, score, minimize):
        best, first, *_, last = [next(iter(preds)), *sorted(set(preds) - {next(iter(preds))})]
        return {epoch: 1 / 3 for epoch in sorted((best, first, last))}

    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", choose)


def _record(states):
    def callback(info):
        for member in info.members:
            states.setdefault(member, {})[info.epoch + 1] = info.state_dict(member)

    return callback


def _outputs(est, member, state, x):
    """What a member's network predicts with other weights, before the target scale."""
    net = copy.deepcopy(est.models_[member]).eval()
    net.load_state_dict(state)
    tables = map(torch.from_numpy, est.preprocessor_.transform(x))
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=est.amp_predict):
        out = apply_transform(net(*tables), est.transform_name_).float().numpy()
    return out[:, 0] if out.shape[1] == 1 else out


def _score(est, y):
    metric, inverse = est._resolve_metrics(est.objective_)[0], est._inverse_target()
    sign, target = 1 if metric.minimize else -1, est._encode_eval_target(y)
    return lambda pred: sign * evaluate_metric(metric, target, inverse(pred) if inverse else pred)


def _by_hand(est, member, states, kept, xv, yv):
    """The weights that greedy selection gives to the best epoch and the ``kept`` ones."""
    best, score = est.best_iterations_[member] + 1, _score(est, yv)
    epochs = [best, *(e for e in kept if e != best and e in states)]
    preds = {e: _outputs(est, member, states[e], xv) for e in epochs}
    picked, scores = [], []
    for _ in range(10):
        tried = {e: score(np.mean([preds[p] for p in (*picked, e)], axis=0)) for e in epochs}
        picked.append(min(tried, key=tried.get))
        scores.append(tried[picked[-1]])
    chosen = picked[: int(np.argmin(np.round(scores, 9))) + 1]
    return {e: chosen.count(e) / len(chosen) for e in set(chosen)}


def _check_by_hand(est, states, kept, xv, yv):
    """Weights and predictions; returns the number of epochs in each mixture."""
    outputs = []
    for member, weights in enumerate(est.snapshot_weights_):
        want = _by_hand(est, member, states[member], kept, xv, yv)
        assert weights == pytest.approx(want) and list(weights) == sorted(weights)
        outputs.append(sum(w * _outputs(est, member, states[member][e], xv)
                           for e, w in want.items()))
    inverse = est._inverse_target() or (lambda pred: pred)
    np.testing.assert_allclose(
        est._predict_transformed(xv), np.mean(outputs, axis=0), rtol=1e-4, atol=1e-5
    )
    public = est.predict_proba(xv) if hasattr(est, "classes_") else est.predict(xv)
    if public.ndim == 2 and outputs[0].ndim == 1:
        public = public[:, 1]
    np.testing.assert_allclose(public, inverse(np.mean(outputs, axis=0)), rtol=1e-4, atol=1e-5)
    return [len(weights) for weights in est.snapshot_weights_]


# --------------------------------------------------------------------- #
# Which epochs
# --------------------------------------------------------------------- #
def test_the_ends_of_the_cycles():
    assert cycle_ends("coslog4", 48) == [3, 10, 22]
    assert cycle_ends("cos_log_15", 24) == [2, 5, 11]
    assert cycle_ends("sqrt_cos", 20) == [4, 8, 12, 16]


@pytest.mark.parametrize("option", [{"snapshots": "cycles"}, {"early_stopping_rounds": "cycle"}])
@pytest.mark.parametrize("schedule", ["none", "cosine", "flat_cos", "flat_anneal", "onecycle",
                                      "invsqrtp1e-3"])
def test_a_schedule_without_cycles_names_the_alternative(data, option, schedule):
    x, y, xv, yv = data
    est = MasaClassifier(**{**_KW, "lr_scheduler": schedule}, **option)
    with pytest.raises(ValueError, match=r"no cycle.*snapshots=\[.*early_stopping_rounds="):
        est.fit(x, y, eval_set=[(xv, yv)])


@pytest.mark.parametrize("snapshots", [
    [], (), [0], [25], [3, 3], [2.0], [True], ["3"], "cycle", "", 5, [[1, 2]], np.array([1.5]),
])
def test_other_epochs_are_refused_before_training(data, snapshots):
    x, y, xv, yv = data
    with pytest.raises(ValueError, match="snapshots must be"):
        MasaClassifier(**_KW, snapshots=snapshots).fit(
            x, y, eval_set=[(xv, yv)], callbacks=[lambda info: pytest.fail("trained")])


# --------------------------------------------------------------------- #
# Weights and predictions
# --------------------------------------------------------------------- #
CASES = {
    "plain": {},
    "ema": dict(ema_decay=0.9),
    "eval-every": dict(eval_every=7),
    "members": dict(n_ens=2),
    "vectorized": dict(n_ens=3, ens_mode="vectorized", ema_decay=0.8, eval_every=5),
    "inner": dict(model="tabm", model_params={"k": 3, "d": 8, "n_blocks": 1}, learning_rate=0.02),
    "batchnorm": dict(model="resnet", model_params={"d": 8, "n_blocks": 1}, learning_rate=0.02),
    "auc": dict(eval_metric="auc"),
}


@pytest.mark.parametrize("name", CASES)
def test_a_classifier_equals_the_mixture_by_hand(data, name):
    x, y, xv, yv = data
    for seed in range(5):  # one epoch may be best alone, which would show nothing
        states = {}
        est = MasaClassifier(**{**_KW, **CASES[name]}, snapshots="cycles", random_state=seed)
        est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
        if max(_check_by_hand(est, states, _CYCLES, xv, yv)) > 1:
            break
    else:
        pytest.fail("no fit mixed several epochs")
    every = CASES[name].get("eval_every", 1)
    scored = [e for e in range(24) if e % every == 0 or e + 1 in _CYCLES]
    for history in est.member_evals_results_:
        assert len(next(iter(history["valid_0"].values()))) == len(scored)
    assert set(est.best_iterations_) <= set(scored)


@pytest.mark.parametrize("extra", [
    {}, dict(clip_predictions=True), dict(objective="poisson"),
    dict(n_ens=2, ens_mode="vectorized", eval_metric="mae"),
])
def test_a_regressor_equals_the_mixture_by_hand(numbers, extra):
    x, y, xv, yv = numbers
    states = {}
    kept = list(range(1, 25, 2))
    est = MasaRegressor(**_KW, **extra, snapshots=kept)
    est.fit(x, np.abs(y), eval_set=[(xv, np.abs(yv))], callbacks=[_record(states)])
    assert max(_check_by_hand(est, states, kept, xv, np.abs(yv))) > 1


def test_several_classes_and_targets(data):
    x, y, xv, yv = data
    states = {}
    three = MasaClassifier(**_KW, snapshots="cycles")
    y3, yv3 = y + (x[:, 2] > 0), yv + (xv[:, 2] > 0)
    three.fit(x, y3, eval_set=[(xv, yv3)], callbacks=[_record(states)])
    assert max(_check_by_hand(three, states, _CYCLES, xv, yv3)) > 1
    states = {}
    two = MasaRegressor(**_KW, snapshots="cycles")
    two.fit(x, x[:, :2] * [1, 30], eval_set=[(xv, xv[:, :2] * [1, 30])],
            callbacks=[_record(states)])
    _check_by_hand(two, states, _CYCLES, xv, xv[:, :2] * [1, 30])
    assert two.predict(xv).shape == (120, 2)


@pytest.mark.parametrize("metric", ["logloss", "accuracy", "auc", "balanced_accuracy"])
@pytest.mark.parametrize("snapshots", ["cycles", range(1, 25)])
def test_the_mixture_is_never_worse_on_the_validation_rows(data, metric, snapshots):
    x, y, xv, yv = data
    est = MasaClassifier(**_KW, eval_metric=metric, snapshots=snapshots)
    est.fit(x, y, eval_set=[(xv, yv)])
    sign = 1 if metric == "logloss" else -1
    assert _score(est, yv)(est.predict_proba(xv)[:, 1]) <= sign * est.best_score_ + 1e-7


def test_what_describes_the_best_epoch_does_not_change(data):
    x, y, xv, yv = data
    fit = dict(eval_set=[(xv, yv), (x, y)])
    mixed = MasaClassifier(**_KW, n_ens=2, snapshots=[3, 9, 14, 20]).fit(x, y, **fit)
    plain = MasaClassifier(**_KW, n_ens=2, restore_best=True).fit(x, y, **fit)
    assert plain.snapshot_weights_ is None
    for name in ("best_iteration_", "best_iterations_", "best_score_", "best_scores_",
                 "evals_result_", "member_evals_results_"):
        assert getattr(mixed, name) == getattr(plain, name)
    for a, b in zip(mixed.models_, plain.models_, strict=True):
        for name, value in a.state_dict().items():
            assert torch.equal(value, b.state_dict()[name])
    assert max(map(len, mixed.snapshot_weights_)) > 1
    mixed.set_params(snapshots=None).fit(x, y)
    assert mixed.snapshot_weights_ is None  # a new fit forgets the old mixture


def test_loop_and_vectorized_agree(data):
    x, y, xv, yv = data
    kw = {**_KW, "batch_size": None, "n_ens": 2, "snapshots": "cycles"}  # the same batches
    loop, vectorized = (
        MasaClassifier(**kw, ens_mode=mode).fit(x, y, eval_set=[(xv, yv)])
        for mode in ("loop", "vectorized")
    )
    assert loop.best_iterations_ == vectorized.best_iterations_
    for a, b in zip(loop.snapshot_weights_, vectorized.snapshot_weights_, strict=True):
        assert a == pytest.approx(b)
    assert max(map(len, loop.snapshot_weights_)) > 1
    np.testing.assert_allclose(
        loop.predict_proba_members(xv), vectorized.predict_proba_members(xv), atol=2e-3
    )


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_members_with_other_settings(data, mode):
    x, y, xv, yv = data
    states = {}
    est = MasaClassifier(
        **_KW, n_ens=3, ens_mode=mode, snapshots="cycles",
        member_params=[{"stop_epoch": 9}, {"learning_rate": 0.03},
                       {"model_params": {"hidden_sizes": [8]}}],
    )
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    for member, kept in enumerate([(2, 5, 9), _CYCLES, _CYCLES]):  # 9: its last epoch
        assert est.snapshot_weights_[member] == pytest.approx(
            _by_hand(est, member, states[member], kept, xv, yv))
    members = est.predict_proba_members(xv)
    np.testing.assert_allclose(members.mean(axis=1), est.predict_proba(xv), atol=1e-6)


def test_inner_members_count_as_often_as_before(data):
    x, y, xv, yv = data
    est = MasaClassifier(
        **{**_KW, "model": "tabm", "model_params": {"d": 8, "n_blocks": 1}, "n_ens": 2},
        member_params=[{"model_params": {"k": 7}}, {"model_params": {"k": 3}}],
        snapshots=list(range(1, 25)),
    ).fit(x, y, eval_set=[(xv, yv)])
    assert max(map(len, est.snapshot_weights_)) > 1
    members = est.predict_proba_members(xv)
    assert members.shape == (120, 10, 2)
    np.testing.assert_allclose(members.mean(axis=1), est.predict_proba(xv), atol=1e-6)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
@pytest.mark.parametrize("how", ["patience", "callback", "stop_epoch"])
def test_the_last_epoch_is_the_last_that_runs(data, mode, how):
    x, y, xv, yv = data
    options = {"patience": dict(early_stopping_rounds=3), "callback": dict(eval_every=5),
               "stop_epoch": dict(stop_epoch=8, eval_every=5)}[how]
    states = {}

    def stop(info):
        if how == "callback" and info.epoch == 7:
            info.stop()

    kw = dict(**_KW, n_ens=2, ens_mode=mode, **options)
    fit = dict(eval_set=[(xv, yv)], callbacks=[_record(states), stop])
    est = MasaClassifier(**kw, snapshots="cycles").fit(x, y, **fit)
    for member in range(2):
        last = 8
        if how == "patience":
            last = est.best_iterations_[member] + 1 + 3
            assert last < 24
        assert est.snapshot_weights_[member] == pytest.approx(
            _by_hand(est, member, states[member], (*(e for e in _CYCLES if e < last), last),
                     xv, yv))
    named = MasaClassifier(**kw, snapshots=[2, 20]).fit(x, y, **fit)
    for member, weights in enumerate(named.snapshot_weights_):  # neither the last nor 20
        assert set(weights) <= {2, named.best_iterations_[member] + 1}


def test_the_weights_are_chosen_on_what_predict_gives(data):
    """model="gpt" scores a fit with fewer column orders than it predicts with."""
    x, y, xv, yv = data
    table, valid = (pd.DataFrame(np.round(part), columns=list("abcd")) for part in (x, xv))
    states = {}
    est = MasaClassifier(
        model="gpt", model_params={"d_model": 16, "n_layers": 1, "n_heads": 2, "n_fit_orders": 1},
        n_epochs=12, batch_size=16, learning_rate=0.01, device="cpu", n_threads=1,
        snapshots=range(1, 13),
    ).fit(table, y, eval_set=[(valid, yv)], callbacks=[_record(states)])
    assert _check_by_hand(est, states, range(1, 13), valid, yv)[0] > 1
    best = _outputs(est, 0, states[0][est.best_iteration_ + 1], valid)
    assert _score(est, yv)(est.predict_proba(valid)[:, 1]) <= _score(est, yv)(best)


def test_the_weights_are_chosen_in_the_precision_of_predict(data):
    x, y, xv, yv = data
    states = {}
    est = MasaClassifier(**_KW, n_ens=3, ens_mode="vectorized", amp_predict=True,
                         snapshots=range(1, 25))
    with pytest.warns(UserWarning, match="amp_predict is ignored"):
        est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert max(_check_by_hand(est, states, range(1, 25), xv, yv)) > 1


def test_a_metric_may_write_into_its_argument(data):
    x, y, xv, yv = data

    def hits(y_true, pred):
        return float(((pred > 0.5) == y_true).mean())

    def rounds_in_place(y_true, pred):
        pred[:] = pred > 0.5
        return hits(y_true, pred)

    a, b = (
        MasaClassifier(
            **_KW, snapshots=range(1, 25), eval_metric=make_metric(metric, "hits", minimize=False)
        ).fit(x, y, eval_set=[(xv, yv)])
        for metric in (hits, rounds_in_place)
    )
    assert len(a.snapshot_weights_[0]) > 1 and a.snapshot_weights_ == b.snapshot_weights_


class _Registered(torch.nn.Module):
    def __init__(self, embedding, out_dim, buffered=False):
        super().__init__()
        self.embedding, self.output_layer = embedding, torch.nn.Linear(embedding.d_out, out_dim)
        self.scale = 1.0
        if buffered:
            del self.scale
            self.register_buffer("scale", torch.tensor(1.0), persistent=False)

    def forward(self, x_num, x_cat):
        return self.output_layer(self.embedding(x_num, x_cat)) * self.scale


@pytest.fixture
def registered():
    yield lambda model: register_model("registered")(model)
    del _MODEL_REGISTRY["registered"]


@pytest.mark.parametrize("mode", ["loop", "vectorized", "saved"])
def test_a_model_that_reads_its_schedule_when_it_predicts(tmp_path, data, registered, mode):
    """If its state holds the value, each epoch has its own; else all have the last one."""
    @registered
    class Cooling(_Registered):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if mode == "saved":
                self.register_buffer("scale", self._buffers.pop("scale"))

        def set_schedule_t(self, t):
            if "scale" in self._buffers:
                self.scale.fill_(4 - 3.5 * t)
            else:
                self.scale = 4 - 3.5 * t

    x, y, xv, yv = data
    states = {}
    kw = {**_KW, "model": "registered", "model_params": {"buffered": mode != "loop"},
          "learning_rate": 1.0, "ens_mode": "vectorized" if mode == "vectorized" else "loop"}
    est = MasaClassifier(**kw, n_ens=2, snapshots=range(1, 25))
    fit = dict(eval_set=[(xv, yv)], checkpoint_dir=tmp_path)
    est.fit(x, y, **fit, callbacks=[_record(states)])
    assert max(_check_by_hand(est, states, range(1, 25), xv, yv)) > 1
    for net, seen in zip(est.models_, states.values(), strict=True):
        best = seen[est.best_iterations_[est.models_.index(net)] + 1]
        assert all(torch.equal(value, best[name]) for name, value in net.state_dict().items())
    again = clone(est).fit(x, y, **fit)  # only reads the files of the finished fit
    assert again.snapshot_weights_ == est.snapshot_weights_
    np.testing.assert_array_equal(again.predict_proba(xv), est.predict_proba(xv))


@pytest.mark.parametrize("how", ["attribute", "buffer", "list", "saved", "norm"])
def test_a_model_that_keeps_a_tensor_of_its_last_step(data, registered, how):
    """deepcopy alone refuses its graph."""
    @registered
    class Remembering(_Registered):
        mean = 0.0

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if how == "norm":  # keeps the normed weight
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    torch.nn.utils.spectral_norm(self.output_layer)

        def forward(self, x_num, x_cat):
            if self.training:
                self.mean = 3 + x_num.detach().mean(0)
            out = super().forward(x_num - self.mean, x_cat)
            if self.training and how in ("buffer", "saved"):
                self.register_buffer("last", out.mean(0), persistent=how == "saved")
            elif self.training and how != "norm":
                self.last = {"of": [out]} if how == "list" else out
            return out

    x, y, xv, yv = data
    states = {}
    kw = {**_KW, "model": "registered", "model_params": None,
          "learning_rate": 3.0 if how == "norm" else 1.0}
    est = MasaClassifier(**kw, snapshots=range(1, 25))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    net = est.models_[0]  # the check copies it
    if how == "norm":
        net(*map(torch.from_numpy, est.preprocessor_.transform(x[:2])))
        net.output_layer.weight = net.output_layer.weight.detach()
    else:
        net.last = net.last.detach() if how in ("buffer", "saved") else None
    assert _check_by_hand(est, states, range(1, 25), xv, yv)[0] > 1


def _registered_kw(**change):
    return {**_KW, "model": "registered", "model_params": None, "learning_rate": 1.0, **change}


@pytest.mark.parametrize("how, mode", [
    ("detached", "loop"), ("buffer", "loop"), ("list", "loop"), ("hook", "loop"),
    ("detached", "vectorized"),  # vmap gives weights to the names of the state only
])
def test_a_registered_network_predicts_with_the_weights_of_each_epoch(
        tmp_path, data, registered, how, mode):
    """A copy would go on reading a view of a weight, or what a hook writes, of the network that
    it was copied from. So there is no copy: it is the network with other weights in it."""
    @registered
    class Tied(_Registered):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            tied = self.output_layer.weight.detach().t()
            if how == "buffer":
                self.register_buffer("tied", tied, persistent=False)
            elif how == "hook":
                self.output_layer.register_forward_hook(
                    lambda module, args, out: setattr(self, "written", out))
            else:
                self.tied = [tied] if how == "list" else tied

        def forward(self, x_num, x_cat):
            hidden = self.embedding(x_num, x_cat)
            if self.training or how == "hook":
                out = self.output_layer(hidden)
                return self.written if how == "hook" else out
            return hidden @ (self.tied[0] if how == "list" else self.tied) + self.output_layer.bias

    x, y, xv, yv = data
    kw = _registered_kw(ens_mode=mode, n_ens=1 + (mode == "vectorized"))
    est, states = MasaClassifier(**kw, snapshots=range(1, 25)), {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)], checkpoint_dir=tmp_path)
        again = clone(est).fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=tmp_path)
    assert max(map(len, est.snapshot_weights_)) > 1
    _expect_by_swapping(est, states, xv)
    assert again.snapshot_weights_ == est.snapshot_weights_
    np.testing.assert_array_equal(again.predict_proba(xv), est.predict_proba(xv))
    # What docs/design.md says instead of copy.deepcopy and pickle, which part views and hooks.
    est.save_model(tmp_path / "m")
    loaded = MasaClassifier.load_model(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict_proba(xv), est.predict_proba(xv))


def _expect_by_swapping(est, states, x):
    """Every epoch is the one network with other weights in it, which then has its own again."""
    before = est.predict_proba(x)
    own = [copy.deepcopy(net.state_dict()) for net in est.models_]
    members = []
    for net, seen, weights in zip(est.models_, states.values(), est.snapshot_weights_, strict=True):
        single, mixed = copy.copy(est), 0.0
        single.snapshot_weights_, single.models_, single.model_ = None, [net], net
        mine = copy.deepcopy(net.state_dict())
        for epoch, weight in weights.items():
            net.load_state_dict(seen[epoch])
            mixed = mixed + weight * single.predict_proba(x)
        net.load_state_dict(mine)
        members.append(mixed)
    np.testing.assert_allclose(before, np.mean(members, axis=0), atol=1e-6)
    np.testing.assert_array_equal(est.predict_proba(x), before)
    for net, state in zip(est.models_, own, strict=True):
        assert all(torch.equal(value, state[name]) for name, value in net.state_dict().items())


@pytest.mark.parametrize("keeps", ["all", "mean", "largest", "mean of enough rows"])
def test_a_hook_that_keeps_something_of_the_rows(data, registered, keeps, three_epochs):
    """Other rows than those of ``valid_0`` get what belongs to them."""
    @registered
    class Watched(_Registered):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            make = {"all": lambda out: out, "largest": lambda out: out.abs().max()}.get(
                keeps, lambda out: out.mean(0))
            self.embedding.register_forward_hook(
                lambda module, args, out: setattr(self, "seen", make(out)))

        def forward(self, x_num, x_cat):
            if keeps == "mean of enough rows" and not self.training:
                x_num.sum(1).topk(100)
            hidden = self.embedding(x_num, x_cat)
            if keeps == "all":
                return self.output_layer(self.seen)
            hidden = hidden / self.seen if keeps == "largest" else hidden - self.seen
            return self.output_layer(hidden)

    x, y, xv, yv = data
    est, states = MasaClassifier(**_registered_kw(), snapshots=range(1, 25)), {}
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert len(est.snapshot_weights_[0]) == 3
    _expect_by_swapping(est, states, 3 * x + 1)


def test_a_network_that_looks_a_column_up(data, registered):
    """A trial with other values than those of the table would ask for rows that there are not,
    after which a CUDA device does nothing anymore."""
    @registered
    class Hours(_Registered):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.hour = torch.nn.Embedding(24, self.output_layer.out_features)

        def forward(self, x_num, x_cat):
            hours = x_num[:, 0].long()
            assert 0 <= hours.min() and hours.max() < 24
            return super().forward(x_num, x_cat) + self.hour(hours)

    x, y, xv, yv = data
    x[:, 0], xv[:, 0] = np.arange(120) % 24, np.arange(120) % 24
    est = MasaClassifier(**_registered_kw(numeric_scaler="none"), snapshots=range(1, 25))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(x, y, eval_set=[(xv, yv)])


@pytest.mark.parametrize("last", [False, True])
def test_what_a_network_saves_while_it_predicts_is_not_left_over(
        data, registered, monkeypatch, last):
    """Also not if the best epoch is the last one that predicts, with no other after it."""
    def choose(preds, score, minimize):
        best, first, *_, end = [next(iter(preds)), *sorted(set(preds) - {next(iter(preds))})]
        return {epoch: 1 / 2 for epoch in sorted((best, first if last else end))}

    monkeypatch.setattr("masamlp.core.snapshots.choose_weights", choose)

    @registered
    class Scaled(_Registered):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.register_buffer("top", torch.ones(()))

        def forward(self, x_num, x_cat):
            if not self.training:
                self.top.copy_(torch.maximum(self.top, x_num.abs().max()))
            return super().forward(x_num / self.top, x_cat)

    x, y, xv, yv = data
    states = {}
    est = MasaClassifier(**_registered_kw(numeric_scaler="none"), snapshots=range(1, 25))
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert [*est.snapshot_weights_[0]].index(est.best_iteration_ + 1) == last
    best = states[0][est.best_iteration_ + 1]
    before = est.predict_proba(xv)
    est.predict_proba(100 * xv)
    np.testing.assert_array_equal(est.predict_proba(xv), before)
    for name, value in best.items():
        assert torch.equal(est.model_.state_dict()[name], value)


@pytest.mark.parametrize("static", [(), ("rows",)])
def test_copies_do_not_share_what_a_network_computes_from_its_weights(data, registered, static):
    """It is computed once after the weights were loaded, into a buffer that is not saved."""
    @registered
    class Lazy(_Registered):
        static_state_keys = static

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.register_buffer("tied", self.output_layer.weight.detach().clone(), False)
            self.fresh = False
            self.register_load_state_dict_post_hook(lambda m, keys: setattr(m, "fresh", False))

        def forward(self, x_num, x_cat):
            hidden = self.embedding(x_num, x_cat)
            if self.training:
                self.fresh = False
                return self.output_layer(hidden)
            if not self.fresh:
                self.tied.copy_(self.output_layer.weight.detach())
                self.fresh = True
            return hidden @ self.tied.t() + self.output_layer.bias

    x, y, xv, yv = data
    states = {}
    kw = {**_KW, "model": "registered", "model_params": None, "learning_rate": 1.0}
    est = MasaClassifier(**kw, snapshots=range(1, 25))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert len(est.snapshot_weights_[0]) > 1
    first = est.predict_proba(xv)
    np.testing.assert_array_equal(est.predict_proba(xv), first)
    assert _check_by_hand(est, states, range(1, 25), xv, yv)[0] > 1


def test_copies_share_the_rows_and_what_is_made_of_them(data):
    x, y, _, _ = data
    kw = {**_KW, "n_epochs": 1, "model": "gnn", "model_params": _RETRIEVAL["gnn"]}
    net = MasaClassifier(**kw).fit(x, y).models_[0]
    twin = dict(copy_network(net).named_buffers())
    own = net.state_dict().keys() - set(net.static_state_keys)
    buffers = dict(net.named_buffers())
    assert {"nodes", "cand_y", "keys.0.values"} <= buffers.keys() - own
    for name, buffer in buffers.items():
        assert (twin[name] is buffer) == (name not in own)


@pytest.mark.parametrize("part", ["whole", "trunk"])
@pytest.mark.parametrize("how", ["hook", "pre-hook", "forward", "activation", "wrapped"])
def test_a_built_in_network_that_a_function_changes(data, registered, how, part, three_epochs):
    """All its parts are built in, but copies would go on reading the scale of the first one."""
    @registered
    @(functools.wraps(GRNNet) if how == "wrapped" else lambda builder: builder)
    def scaled(embedding, out_dim):
        if how == "activation":
            net = RealMLPNet(embedding, out_dim, hidden_sizes=[8], use_parametric_act=True)
            net.scale = torch.nn.Parameter(torch.zeros(()))
            for module in net.modules():
                if hasattr(module, "fn"):
                    module.fn = lambda x: x * torch.sigmoid(net.scale * x)
            return net
        net = GRNNet(embedding, out_dim)
        net.scale = torch.nn.Parameter(torch.zeros(()))
        if how in ("hook", "wrapped"):
            net.register_forward_hook(lambda module, args, out: out * net.scale.exp())
        elif how == "pre-hook":
            net.output_layer.register_forward_pre_hook(lambda m, args: args[0] * net.scale.exp())
        else:
            whole = net.forward
            net.forward = lambda x_num, x_cat: whole(x_num, x_cat) * net.scale.exp()
        return net

    x, y, xv, yv = data
    kw = _registered_kw()
    if part == "trunk":
        kw.update(model="gnn", model_params={"trunk": "registered", "trunk_params": {}})
    est, states = MasaClassifier(**kw, snapshots=range(1, 25)), {}
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert len(est.snapshot_weights_[0]) == 3
    assert all(isinstance(net, EpochWeights) for net in est._snapshot_models[0].values())
    _expect_by_swapping(est, states, xv)


class _Waiting(_Registered):
    """Stops in the middle of a prediction, if asked, with whatever weights it has then."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = None

    def forward(self, x_num, x_cat):
        if self.gate is not None:
            self.gate(self)
        return super().forward(x_num, x_cat)

    def __getstate__(self):
        return {**self.__dict__, "gate": None}


@pytest.mark.parametrize("how", ["save_model", "pickle", "deepcopy", "init_model", "checkpoint"])
def test_what_is_read_while_another_thread_predicts(tmp_path, data, registered, three_epochs, how):
    """The network has the weights of the best epoch then, not of the one that it predicts with."""
    registered(_Waiting)
    x, y, xv, yv = data
    fit = dict(eval_set=[(xv, yv)])
    est = MasaClassifier(**_registered_kw(), snapshots=range(1, 25)).fit(x, y, **fit)
    want, net = est.predict_proba(xv), est.model_
    best = net.output_layer.weight.detach().clone()

    def read():
        if how == "save_model":
            est.save_model(tmp_path / "m")
            return MasaClassifier.load_model(tmp_path / "m").predict_proba(xv)
        if how in ("pickle", "deepcopy"):
            copied = pickle.loads(pickle.dumps(est)) if how == "pickle" else copy.deepcopy(est)
            return copied.predict_proba(xv)
        on = clone(est).set_params(snapshots=None, learning_rate=1e-3, n_epochs=2)
        more = dict(fit, checkpoint_dir=tmp_path) if how == "checkpoint" else fit
        return on.fit(x, y, init_model=est, **more).predict_proba(xv)

    alone = read()
    reached, go_on = threading.Event(), threading.Event()

    def gate(net):
        if not torch.equal(net.output_layer.weight, best) and not reached.is_set():
            reached.set()
            go_on.wait(20)

    net.gate = gate
    with ThreadPoolExecutor(2) as pool:
        predicted = pool.submit(est.predict_proba, xv)
        assert reached.wait(20)
        meanwhile = pool.submit(read)
        wait([meanwhile], timeout=0.5)  # one that has to wait would do so for ever
        go_on.set()
        np.testing.assert_array_equal(meanwhile.result(20), alone)
        np.testing.assert_array_equal(predicted.result(20), want)
    if how in ("save_model", "pickle", "deepcopy"):
        np.testing.assert_array_equal(alone, want)


def test_an_interrupt_while_the_weights_go_back(
        tmp_path, data, registered, three_epochs, monkeypatch):
    registered(type("Same", (_Registered,), {}))
    x, y, xv, yv = data
    est = MasaClassifier(**_registered_kw(), snapshots=range(1, 25)).fit(x, y, eval_set=[(xv, yv)])
    want, load, calls = est.predict_proba(xv), torch.nn.Module.load_state_dict, []

    def interrupted(net, state, **kwargs):
        load(net, dict(list(state.items())[: 1 if len(calls) == at else None]), strict=False)
        calls.append(1)
        if len(calls) == at + 1:
            raise KeyboardInterrupt

    for at in range(4):  # two other epochs, each put in and taken out again
        calls.clear()
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(torch.nn.Module, "load_state_dict", interrupted)
            est.predict_proba(xv)
        est.save_model(tmp_path / f"m{at}")
        loaded = MasaClassifier.load_model(tmp_path / f"m{at}")
        np.testing.assert_array_equal(loaded.predict_proba(xv), want)
        np.testing.assert_array_equal(est.predict_proba(xv), want)


@pytest.mark.parametrize("how", ["save_model", "pickle", "predict_proba"])
def test_a_network_that_uses_its_estimator_while_it_predicts(
        tmp_path, data, registered, three_epochs, how):
    """A hook or a signal handler can. Its thread does not wait for itself, and goes on with the
    weights that it had."""
    registered(_Waiting)
    x, y, xv, yv = data
    kw = {**_registered_kw(), "eval_batch_size": 16}
    est = MasaClassifier(**kw, snapshots=range(1, 25)).fit(x, y, eval_set=[(xv, yv)])
    want, net, inner = est.predict_proba(xv), est.model_, []

    def gate(_):
        net.gate = None
        if how == "save_model":
            est.save_model(tmp_path / "m")
            inner.append(MasaClassifier.load_model(tmp_path / "m").predict_proba(xv))
        else:
            twin = pickle.loads(pickle.dumps(est)) if how == "pickle" else est
            inner.append(twin.predict_proba(xv))
        net.gate = gate

    net.gate = gate
    np.testing.assert_array_equal(est.predict_proba(xv), want)
    assert len(inner) >= 3 * (len(xv) // 16)
    for got in inner:
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize(
    "how", ["predict", "save_model", "pickle", "deepcopy", *(f"interrupt {i}" for i in range(1, 6))]
)
def test_weights_that_were_changed_after_the_fit(
        tmp_path, data, registered, three_epochs, monkeypatch, how):
    """By more training or an average. They replace those of the best epoch, as they do in a
    built-in network, and no prediction may take them back."""
    registered(_Waiting)
    x, y, xv, yv = data
    est = MasaClassifier(**_registered_kw(), snapshots=range(1, 25)).fit(x, y, eval_set=[(xv, yv)])
    before, bias = est.predict_proba(xv), est.model_.output_layer.bias
    if how.startswith("interrupt"):  # wherever weights are put in or taken out
        load, calls = torch.nn.Module.load_state_dict, []

        def interrupted(net, state, **kwargs):
            calls.append(1)
            if len(calls) in (int(how[-1]), int(how[-1]) + 1):  # an impatient user
                raise KeyboardInterrupt
            return load(net, state, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.nn.Module, "load_state_dict", interrupted)
            with contextlib.suppress(KeyboardInterrupt):
                est.predict_proba(xv)
            assert len(calls) >= int(how[-1])
    with torch.no_grad():
        bias.add_(1.0)
    changed = bias.detach().clone()
    parts = [weight * _alone(est, state, xv) for state, weight in _states(est)]
    if how == "save_model":
        est.save_model(tmp_path / "m")
        est = MasaClassifier.load_model(tmp_path / "m")
    elif how in ("pickle", "deepcopy"):
        est = pickle.loads(pickle.dumps(est)) if how == "pickle" else copy.deepcopy(est)
    for _ in range(2):
        got = est.predict_proba(xv)
        np.testing.assert_allclose(got, sum(parts), atol=1e-6)
        assert torch.equal(est.model_.output_layer.bias, changed)
    assert not np.allclose(got, before)


def _states(est):
    """The weights that a prediction mixes: those that the network has now for the best epoch."""
    now = {name: value.clone() for name, value in est.model_.state_dict().items()}
    others = est._snapshot_models[0]
    return [(others[epoch].state_dict() if epoch in others else now, weight)
            for epoch, weight in est.snapshot_weights_[0].items()]


def _alone(est, state, xv):
    """The prediction of a new network with these weights."""
    alone = clone(est).set_params(snapshots=None, n_epochs=0)
    x, y = xv, np.arange(len(xv)) % len(est.classes_)
    alone.fit(x, y)
    alone.preprocessor_ = est.preprocessor_
    alone.model_.load_state_dict(state)
    return alone.predict_proba(xv).astype(np.float64)


def test_the_table_is_prepared_before_other_threads_have_to_wait(data, registered, three_epochs):
    registered(type("Same", (_Registered,), {}))
    x, y, xv, yv = data
    est = MasaClassifier(**_registered_kw(), snapshots=range(1, 25)).fit(x, y, eval_set=[(xv, yv)])
    transform, free = est.preprocessor_.transform, []

    def watched(X):
        with ThreadPoolExecutor(1) as pool:  # an RLock lets its own thread in
            got = pool.submit(snapshots_mod._SWAPS.acquire, timeout=0.2).result()
            if got:
                pool.submit(snapshots_mod._SWAPS.release).result()
        free.append(got)
        return transform(X)

    est.preprocessor_.transform = watched
    est.predict_proba(xv)
    assert free == [True]


def test_a_checkpoint_does_not_copy_the_rows_of_an_init_model(tmp_path, data, monkeypatch):
    x, y, _, _ = data
    kw = {**_KW, "n_epochs": 1, "model": "modernnca", "model_params": _RETRIEVAL["modernnca"]}
    old, seen = MasaClassifier(**kw).fit(x, y), []
    real = sklearn_mod.fingerprint

    def spy(settings, *args, **kwargs):
        seen.append(settings["init_model"])
        return real(settings, *args, **kwargs)

    monkeypatch.setattr(sklearn_mod, "fingerprint", spy)
    MasaClassifier(**kw).fit(x, y, init_model=old, checkpoint_dir=tmp_path)
    [[begins]], state = seen, old.model_.state_dict()
    begins = dict(begins)
    assert list(begins) == list(state)
    static = state.keys() & set(old.model_.static_state_keys)
    assert static and all(begins[name].data_ptr() == state[name].data_ptr() for name in static)
    assert all(torch.equal(begins[name], value) for name, value in state.items())


def test_no_more_networks_than_epochs(data, monkeypatch, three_epochs):
    """On a GPU there may be no room for another one."""
    x, y, xv, yv = data
    made, real = [], snapshots_mod.copy_network
    monkeypatch.setattr(snapshots_mod, "copy_network", lambda net: made.append(1) or real(net))
    est = MasaClassifier(**_KW, snapshots=range(1, 25)).fit(x, y, eval_set=[(xv, yv)])
    assert len(made) == len(est._snapshot_models[0]) == 2


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork:DeprecationWarning")
def test_a_fork_while_another_thread_predicts():
    """The child has no thread that would let go of the lock."""
    held = threading.Event()

    def hold():
        with snapshots_mod._SWAPS:
            held.set()
            time.sleep(0.3)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait()
    child = os.fork()
    if child == 0:
        os._exit(0 if snapshots_mod._SWAPS.acquire(timeout=5) else 1)
    thread.join()
    assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0
    thread = threading.Thread(target=hold)  # and here the lock is free again
    held.clear()
    thread.start()
    assert held.wait(5)
    thread.join()


def test_threads_that_predict_at_once_do_not_mix_up_the_weights(data, registered, three_epochs):
    registered(type("Same", (_Registered,), {}))
    x, y, xv, yv = data
    est = MasaClassifier(**_registered_kw(), snapshots=range(1, 25)).fit(x, y, eval_set=[(xv, yv)])
    assert len(est.snapshot_weights_[0]) == 3
    want = est.predict_proba(xv)
    with ThreadPoolExecutor(4) as pool:
        for got in pool.map(lambda _: est.predict_proba(xv), range(40)):
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("model", ["realmlp", "modernnca"])
def test_built_in_networks_have_copies(data, model, three_epochs):
    """Which keep the encoded rows of a retrieval model from one prediction to the next."""
    x, y, xv, yv = data
    est = MasaClassifier(**{**_KW, "model": model, "model_params": _RETRIEVAL.get(model)},
                         snapshots=range(1, 25))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        est.fit(x, y, eval_set=[(xv, yv)])
    assert len(est.snapshot_weights_[0]) == 3
    assert all(type(net) is type(est.model_) for net in est._snapshot_models[0].values())


def test_an_error_while_epochs_are_mixed_does_not_lose_the_fit(data, monkeypatch):
    """Such as a full GPU."""
    x, y, xv, yv = data
    fit = dict(eval_set=[(xv, yv)])
    alone = MasaClassifier(**_KW, restore_best=True).fit(x, y, **fit)
    predict = sklearn_mod.predict_transformed
    for last in range(5):
        calls = []

        def fails(*args, calls=calls, last=last, **kwargs):
            calls.append(1)
            if len(calls) > last:
                raise RuntimeError("out of memory")
            return predict(*args, **kwargs)

        monkeypatch.setattr(sklearn_mod, "predict_transformed", fails)
        with pytest.warns(UserWarning, match="best epoch alone: out of memory"):
            est = MasaClassifier(**_KW, snapshots=range(1, 25)).fit(x, y, **fit)
        monkeypatch.undo()
        assert est.snapshot_weights_ == [{alone.best_iteration_ + 1: 1.0}]
        np.testing.assert_array_equal(est.predict_proba(xv), alone.predict_proba(xv))


def test_a_schedule_value_that_depends_on_a_weight(tmp_path, data, registered):
    """A finished checkpoint gives it from the trained weight, not from that of the start."""
    @registered
    class Gain(_Registered):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.log_gain = torch.nn.Parameter(torch.zeros(()))

        def set_schedule_t(self, t):
            self.scale = (1 + t) * self.log_gain.detach().exp()

        def forward(self, x_num, x_cat):
            return super().forward(x_num, x_cat) + 0 * self.log_gain + (self.log_gain - 1) ** 2

    x, y, xv, yv = data
    kw = {**_KW, "model": "registered", "model_params": None, "learning_rate": 0.05}
    a, b = (MasaClassifier(**kw).fit(x, y, checkpoint_dir=tmp_path).models_[0] for _ in range(2))
    assert abs(float(a.log_gain.detach())) > 0.2
    assert float(b.scale) == pytest.approx(float(a.scale), rel=0.02)


def test_what_shares_memory_with_a_weight_and_can_be_copied(data, registered):
    """A second name of the weight itself, what the state holds, and a part of a weight that
    does not change."""
    @registered
    class Sharing(_Registered):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            object.__setattr__(self, "alias", self.output_layer.weight)
            self.register_buffer("saved", self.output_layer.weight.detach())
            self.fixed = torch.nn.Parameter(torch.arange(1.0, 5.0), requires_grad=False)
            self.part = self.fixed.detach()[:1]
            self.sparse = torch.eye(2).to_sparse()

        def forward(self, x_num, x_cat):
            out = self.embedding(x_num, x_cat) @ self.alias.t() * self.part
            return out + self.output_layer.bias

    x, y, xv, yv = data
    states = {}
    est = MasaClassifier(**{**_KW, "model": "registered", "model_params": None,
                            "learning_rate": 1.0}, snapshots=range(1, 25))
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert _check_by_hand(est, states, range(1, 25), xv, yv)[0] > 1


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_a_last_batch_without_weight_leaves_the_schedule_where_it_was(tmp_path, registered, mode):
    told = []

    @registered
    class Cooling(_Registered):
        def set_schedule_t(self, t):
            told.append(t)
            self.scale.fill_(4 - 3.5 * t)

    kw = {**_KW, "model": "registered", "model_params": {"buffered": True}, "batch_size": 1,
          "n_epochs": 1, "ens_mode": mode, "n_ens": 1 + (mode == "vectorized")}
    last = set()
    for row in range(4):
        told.clear()
        weight = np.where(np.arange(4) == row, 0.0, 1.0)
        fit = np.arange(4.0)[:, None], [0, 1, 0, 1], weight
        nets = MasaClassifier(**kw).fit(*fit, checkpoint_dir=tmp_path / str(row)).models_
        assert len(told) == 3 + len(nets) - 1 and max(told) == told[-1]
        last.add(told[-1])
        again = MasaClassifier(**kw).fit(*fit, checkpoint_dir=tmp_path / str(row)).models_
        assert {float(net.scale) for net in (*nets, *again)} == {4 - 3.5 * told[-1]}
    assert last == {0.5, 0.75}  # one of the four rows is the last of the epoch


@pytest.mark.parametrize("how", ["attribute", "buffer", "saved"])
def test_a_model_that_learns_something_else_while_it_trains(tmp_path, data, registered, how):
    """A mean of the rows it has seen: only in the last case do the kept weights hold it."""
    @registered
    class Centered(_Registered):
        def forward(self, x_num, x_cat):
            if self.training and not hasattr(self, "mean"):
                mean = 3 + x_num.detach().mean(0)
                if how == "attribute":
                    self.mean = mean
                else:
                    self.register_buffer("mean", mean, persistent=how == "saved")
            return super().forward(x_num - self.mean, x_cat)

    x, y, xv, yv = data
    states = {}
    kw = {**_KW, "model": "registered", "model_params": None, "learning_rate": 1.0}
    est = MasaClassifier(**kw, snapshots=range(1, 25))
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert _check_by_hand(est, states, range(1, 25), xv, yv)[0] > 1


def test_a_model_that_cannot_be_copied(tmp_path, data, registered, three_epochs):
    @registered
    class Locked(_Registered):
        def __init__(self, embedding, out_dim):
            super().__init__(embedding, out_dim)
            self.lock = threading.Lock()

    x, y, xv, yv = data
    est = MasaClassifier(**_registered_kw(), snapshots=range(1, 25)).fit(x, y, eval_set=[(xv, yv)])
    assert len(est.snapshot_weights_[0]) == 3
    est.save_model(tmp_path / "m")
    loaded = MasaClassifier.load_model(tmp_path / "m")
    np.testing.assert_array_equal(loaded.predict_proba(xv), est.predict_proba(xv))


def test_a_vectorized_fit_lets_go_of_the_first_stack(data, monkeypatch):
    x, y, xv, yv = data
    stack, stacked = ensemble_mod.stack_module_state, []

    def watched(models):
        params, buffers = stack(models)
        stacked.extend(map(weakref.ref, [*params.values(), *buffers.values()]))
        return params, buffers

    def nothing_left(info):
        assert stacked and not any(ref() is not None for ref in stacked)

    monkeypatch.setattr(ensemble_mod, "stack_module_state", watched)
    MasaClassifier(**{**_KW, "n_epochs": 2}, n_ens=2, ens_mode="vectorized").fit(
        x, y, callbacks=[nothing_left])


@pytest.mark.skipif(not (torch.backends.mps.is_available() or torch.cuda.is_available()),
                    reason="needs a device with memory of its own")
@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_kept_epochs_do_not_fill_the_device(data, mode):
    x, y, xv, yv = data
    device = "cuda" if torch.cuda.is_available() else "mps"
    used = {"cuda": torch.cuda.memory_allocated, "mps": torch.mps.current_allocated_memory}[device]
    kw = {**_KW, "device": device, "model_params": {"hidden_sizes": [512, 512]}}
    seen = []
    MasaClassifier(**kw, n_ens=2, ens_mode=mode, snapshots=range(1, 25)).fit(
        x, y, eval_set=[(xv, yv)],
        callbacks=[lambda info: seen.append(used()) if info.members[0] == 0 else None])
    assert len(seen) == 24
    assert max(seen[4:]) - seen[3] < 4 * 512 * 512 * 2  # less than the weights of two epochs


def test_a_mixture_of_certain_epochs_is_a_probability(data):
    x, y, xv, yv = data
    est = MasaClassifier(**{**_KW, "n_epochs": 3}, snapshots=[1, 2, 3])
    est.fit(x, y, eval_set=[(xv, yv)])
    est.snapshot_weights_ = [{1: 5 / 9, 2: 3 / 9, 3: 1 / 9}]
    est._snapshot_models = [{e: copy.deepcopy(est.model_) for e in (1, 2, 3)}]
    for net in est._snapshot_models[0].values():
        with torch.no_grad():
            next(m for m in reversed(list(net.modules())) if hasattr(m, "bias")).bias.fill_(99.0)
    proba = est.predict_proba(xv)
    assert proba.dtype == np.float32 and proba[:, 1].max() == 1.0 and proba.min() >= 0.0


def test_the_greedy_choice():
    a, b, bad = (np.float32(values) for values in ([0, 1], [2, 1], [np.nan, 1]))

    def score(pred):
        return float(np.abs(pred - np.float32([0.5, 1])).mean())

    assert choose_weights({7: a, 3: b}, score, minimize=True) == {3: 0.25, 7: 0.75}
    assert choose_weights({7: a, 3: bad}, score, minimize=True) == {7: 1.0}
    assert choose_weights({7: a, 3: a}, score, minimize=True) == {7: 1.0}  # the best comes first
    assert choose_weights({7: b, 3: a}, score, minimize=False) == {7: 1.0}
    # An epoch without a score of its own is not mixed either.
    assert choose_weights(
        {7: a, 3: b}, lambda pred: np.nan if pred[0] == 2 else score(pred), minimize=True
    ) == {7: 1.0}


# --------------------------------------------------------------------- #
# Models that retrieve training rows, and generative ones
# --------------------------------------------------------------------- #
@pytest.mark.parametrize("model", _RETRIEVAL)
def test_retrieval_models_predict_the_same_every_time(data, model):
    x, y, xv, yv = data
    kw = {**_KW, "model": model, "model_params": _RETRIEVAL[model], "learning_rate": 0.02,
          "n_ens": 2, "n_epochs": 16}
    states = {}
    est = MasaClassifier(**kw, snapshots=[3, 6, 9, 12, 16])
    est.fit(x, y, eval_set=[(xv, yv)], callbacks=[_record(states)])
    assert max(_check_by_hand(est, states, [3, 6, 9, 12, 16], xv, yv)) > 1
    best = [{k: v.clone() for k, v in net.state_dict().items()} for net in est.models_]
    first = est.predict_proba(xv)
    members = est.predict_proba_members(xv)
    np.testing.assert_array_equal(est.predict_proba(xv), first)
    np.testing.assert_array_equal(est.predict_proba_members(xv), members)
    np.testing.assert_allclose(members.mean(axis=1), first, atol=1e-6)
    for member, (net, state) in enumerate(zip(est.models_, best, strict=True)):
        for name, value in net.state_dict().items():
            assert torch.equal(value, state[name])
        # The cache of the best epoch's network belongs to its own weights.
        alone = clone(est).set_params(snapshots=None)
        vars(alone).update({**vars(est), "snapshot_weights_": None, "models_": [net]})
        best_epoch = states[member][est.best_iterations_[member] + 1]
        np.testing.assert_allclose(
            alone.predict_proba(xv)[:, 1], _outputs(est, member, best_epoch, xv), atol=_NEAR)
    corpus = est.models_[0].cand_x_num
    nets = [net for nets in est._snapshot_models for net in nets.values()]
    assert nets and all(net.cand_x_num is corpus for net in nets)
    assert all(net.cand_x_num is again.models_[0].cand_x_num
               for again in [pickle.loads(pickle.dumps(est))]
               for nets in again._snapshot_models for net in nets.values())


def test_a_prediction_that_fails_changes_nothing(data, monkeypatch):
    x, y, xv, yv = data
    est = MasaClassifier(**{**_KW, "model": "tabr", "model_params": _RETRIEVAL["tabr"],
                            "n_epochs": 16}, snapshots=range(1, 17))
    est.fit(x, y, eval_set=[(xv, yv)])
    assert len(est.snapshot_weights_[0]) > 1
    before = est.predict_proba(xv)
    predict, calls = sklearn_mod.predict_transformed, []

    def fails_the_second_time(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of luck")
        return predict(*args, **kwargs)

    monkeypatch.setattr(sklearn_mod, "predict_transformed", fails_the_second_time)
    with pytest.raises(RuntimeError, match="out of luck"):
        est.predict_proba(xv[:50])
    np.testing.assert_array_equal(est.predict_proba(xv), before)


def test_a_generative_model_samples_and_explains_with_its_mixture(data):
    x, y, xv, yv = data
    table, valid = (pd.DataFrame(np.round(part), columns=list("abcd")) for part in (x, xv))
    est = MasaClassifier(model="gpt", model_params={"d_model": 16, "n_layers": 1, "n_heads": 2},
                         n_epochs=8, batch_size=32, learning_rate=0.01, device="cpu", n_threads=1,
                         snapshots=range(1, 9))
    est.fit(table, y, eval_set=[(valid, yv)])
    epochs, weights = zip(*est.snapshot_weights_[0].items(), strict=True)
    assert len(epochs) > 1
    nets = [est._snapshot_models[0].get(epoch, est.model_) for epoch in epochs]
    alone, drawn = [], {}
    for i, net in enumerate(nets):
        single = copy.copy(est)
        single.snapshot_weights_, single.models_, single.model_ = None, [net], net
        alone.append(field_log_likelihood(single, valid))

        def count(labels, *args, i=i, draw=net.sample):
            drawn[i] = drawn.get(i, 0) + len(labels)
            return draw(labels, *args)

        net.sample = count
    np.testing.assert_allclose(
        field_log_likelihood(est, valid), np.average(alone, axis=0, weights=weights))
    assert len(sample(est, 1000, random_state=0)) == 1000
    assert sum(drawn.values()) == 1000
    for i, weight in enumerate(weights):
        assert drawn[i] == pytest.approx(1000 * weight, abs=60)
    # One row per call follows the weights too, and a seed always draws the same network.
    drawn.clear()
    rows = [sample(est, 1, random_state=seed) for seed in range(300)]
    for i, weight in enumerate(weights):
        assert drawn[i] == pytest.approx(300 * weight, abs=35)
    pd.testing.assert_frame_equal(rows[7], sample(est, 1, random_state=7))


def test_members_and_epochs_share_the_drawn_rows(data):
    x, y, _, _ = data
    table = pd.DataFrame(np.round(x), columns=list("abcd"))
    est = MasaClassifier(model="gpt", model_params={"d_model": 16, "n_layers": 1, "n_heads": 2},
                         n_epochs=2, batch_size=32, n_ens=2, device="cpu", n_threads=1)
    est.fit(table, y)
    est.snapshot_weights_ = [{1: 0.25, 2: 0.75}, {2: 1.0}]
    est._snapshot_models = [{1: copy.deepcopy(est.model_)}, {}]
    drawn = [0, 0, 0]
    for i, (net, _) in enumerate(net for nets in est._mixtures() for net in nets):

        def count(labels, *args, i=i, draw=net.sample):
            drawn[i] += len(labels)
            return draw(labels, *args)

        net.sample = count
    for seed in range(300):
        sample(est, 1, random_state=seed)
    np.testing.assert_allclose(drawn, [37.5, 112.5, 150], atol=35)


# --------------------------------------------------------------------- #
# Stopping after a cycle
# --------------------------------------------------------------------- #
def _expected_stop(history, ends, n_epochs):
    """Finished epochs, by the definition of the option."""
    for previous, end in zip(ends, ends[1:], strict=False):
        if min(history[previous:end]) >= min(history[:previous]):
            return end
    return n_epochs


@pytest.mark.parametrize("extra", [
    {}, dict(n_ens=3), dict(n_ens=3, ens_mode="vectorized"), dict(snapshots="cycles"),
    dict(n_ens=3, ens_mode="vectorized", snapshots="cycles", ema_decay=0.5),
])
def test_stops_after_the_first_cycle_without_a_better_epoch(data, extra):
    x, y, xv, yv = data
    kw = {**_KW, "lr_scheduler": "sqrt_cos", "n_epochs": 40, **extra}
    ends = [8, 16, 24, 32]
    assert cycle_ends("sqrt_cos", 40) == ends
    whole = MasaClassifier(**kw, restore_best=True).fit(x, y, eval_set=[(xv, yv)])
    est = MasaClassifier(**kw, early_stopping_rounds="cycle").fit(x, y, eval_set=[(xv, yv)])
    stops = []
    for member, history in enumerate(whole.member_evals_results_):
        scores = history["valid_0"]["logloss"]
        stops.append(_expected_stop(scores, ends, 40))
        assert est.member_evals_results_[member]["valid_0"]["logloss"] == scores[: stops[-1]]
        assert est.best_iterations_[member] == int(np.argmin(scores[: stops[-1]]))
    assert min(stops) < 40
    if "snapshots" in extra:
        for weights, stop in zip(est.snapshot_weights_, stops, strict=True):
            assert max(weights) <= stop


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_the_ends_of_cycles_are_always_scored(data, mode):
    x, y, xv, yv = data
    calls = []

    def later_and_later(y_true, pred):  # the best epoch is the first; then only epoch 10
        calls.append(1)
        return {1: 0.5, 5: 0.1}.get(len(calls), 1.0)

    est = MasaClassifier(
        **{**_KW, "lr_scheduler": "sqrt_cos", "n_epochs": 20}, ens_mode=mode, eval_every=3,
        member_params=[{}], early_stopping_rounds="cycle",
        eval_metric=make_metric(later_and_later, minimize=True),
    ).fit(x, y, eval_set=[(xv, yv)])
    # Scored: epochs 0, 3, 6, 7, 9, 11, ... The cycles end with 3, 7, 11 and 15: that up to 7
    # brought nothing, although its last scored epoch on the grid of eval_every was 6.
    assert len(est.evals_result_["valid_0"]["later_and_later"]) == 4
    assert est.best_iteration_ == 0


def test_a_common_epoch_and_realpack_stop_after_a_cycle_too(data):
    x, y, xv, yv = data
    kw = {**_KW, "lr_scheduler": "sqrt_cos", "n_epochs": 40, "early_stopping_rounds": "cycle"}

    shared = MasaClassifier(**kw, n_ens=2, ens_mode="vectorized", epoch_selection="ensemble")
    shared.fit(x, y, eval_set=[(xv, yv)])
    assert len(set(shared.best_iterations_)) == 1
    epochs = {len(history["valid_0"]["logloss"]) for history in shared.member_evals_results_}
    assert len(epochs) == 1 and epochs <= {16, 24, 32}
    pack = RealPackClassifier(MasaClassifier(**kw), n_members=2, top_k=1,
                              search_space={"learning_rate": [0.05, 0.1]})
    pack.fit(x, y, eval_set=[(xv, yv)])
    scores = [h["valid_0"]["logloss"] for h in pack.candidates_.member_evals_results_]
    assert [len(s) for s in scores] == [_expected_stop(s, [8, 16, 24, 32], 40) for s in scores]
    assert min(map(len, scores)) < 40
    assert pack.refit(x, y).predict_proba(xv).shape == (120, 2)


def test_a_score_that_is_never_finite_stops_too(data):
    x, y, xv, yv = data
    metric = make_metric(lambda y, pred: np.nan, name="none", minimize=True)
    epochs = []
    with pytest.raises(ValueError, match="never finite"):
        MasaClassifier(**_KW, early_stopping_rounds="cycle", eval_metric=metric).fit(
            x, y, eval_set=[(xv, yv)], callbacks=[lambda info: epochs.append(info.epoch)])
    assert len(epochs) == 5


# --------------------------------------------------------------------- #
# Checkpoints, copies and files
# --------------------------------------------------------------------- #
class _Interrupt(BaseException):
    """Like KeyboardInterrupt: nothing may catch it."""


RESUMED = {
    "plain": {},
    "ema-every": dict(ema_decay=0.8, eval_every=4),
    "retrieval": dict(model="tabr", model_params=_RETRIEVAL["tabr"]),
    "batchnorm": dict(model="resnet", model_params={"d": 8, "n_blocks": 1}, snapshots=[3, 8, 15]),
    "vectorized": dict(n_ens=3, ens_mode="vectorized", ema_decay=0.8,
                       member_params=[{"stop_epoch": 7}, {}, {"learning_rate": 0.02}]),
    "cycle": dict(early_stopping_rounds="cycle", lr_scheduler="sqrt_cos"),
    "vectorized-cycle": dict(n_ens=2, ens_mode="vectorized", early_stopping_rounds="cycle",
                             lr_scheduler="sqrt_cos", snapshots=None),
}


@pytest.mark.parametrize("name", RESUMED)
@pytest.mark.parametrize("how", ["interrupt", "callback"])
def test_a_resumed_fit_equals_an_uninterrupted_one(tmp_path, data, monkeypatch, name, how):
    monkeypatch.setattr("masamlp.core.checkpoint.MAX_SAVE_SHARE", float("inf"))
    x, y, xv, yv = data
    kw = {**_KW, "snapshots": "cycles", **RESUMED[name]}

    def fit(folder=None, at=None):
        def stop(info):
            if info.epoch == at and how == "interrupt":
                raise _Interrupt
            if info.epoch == at:
                info.stop()

        return MasaClassifier(**kw).fit(
            x, y, eval_set=[(xv, yv)], checkpoint_dir=folder, callbacks=[stop])

    whole = fit()
    for at in (3, 6):
        if how == "interrupt":
            with pytest.raises(_Interrupt):
                fit(tmp_path, at)
        else:
            stopped = fit(tmp_path, at)
            assert max(max(w) for w in stopped.snapshot_weights_ or [{1: 1}]) <= at + 1
    for _ in range(2):  # the second one only loads a finished fit
        resumed = fit(tmp_path)
        assert resumed.snapshot_weights_ == whole.snapshot_weights_
        assert resumed.best_iterations_ == whole.best_iterations_
        assert resumed.member_evals_results_ == whole.member_evals_results_
        np.testing.assert_array_equal(resumed.predict_proba(xv), whole.predict_proba(xv))


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_a_checkpoint_without_the_option_is_as_before(tmp_path, data, mode):
    x, y, xv, yv = data
    names = []
    for snapshots in (None, "cycles"):
        folder = tmp_path / str(snapshots)
        MasaClassifier(**{**_KW, "n_epochs": 8}, n_ens=2, ens_mode=mode, restore_best=True,
                       snapshots=snapshots).fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=folder)
        names.append(set(torch.load(folder / "member000.pt", weights_only=True)))
    assert names[1] ^ names[0] == {"snapshots"}
    both = {"ema", "epochs", "fingerprint", "global_step", "optimizer", "overflows", "rng",
            "scaler", "scheduler", "told_t", "updates"}
    assert names[0] == both | {
        "loop": {"best_state", "evals_result", "extra_modules", "model", "should_stop", "stopper"},
        "vectorized": {"evals_results", "kept", "kept_params", "lost", "params", "stoppers",
                       "training"},
    }[mode]


FILES = {
    "one": {},
    "members": dict(n_ens=2),
    "vectorized": dict(n_ens=2, ens_mode="vectorized"),
    "retrieval": dict(model="modernnca", model_params=_RETRIEVAL["modernnca"], n_ens=2),
    "gnn": dict(model="gnn", model_params=_RETRIEVAL["gnn"], learning_rate=0.1),
}


@pytest.mark.parametrize("name", FILES)
def test_copies_and_saved_models_predict_alike(tmp_path, data, name):
    x, y, xv, yv = data
    kw = {**_KW, "n_epochs": 16, "learning_rate": 0.03, **FILES[name]}
    est = MasaClassifier(**kw, snapshots=np.array([3, 6, 9, 12])).fit(x, y, eval_set=[(xv, yv)])
    assert max(map(len, est.snapshot_weights_)) > 1
    want = est.predict_proba(xv)
    near = _NEAR if name in ("retrieval", "gnn") else 1e-6
    est.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    for again in (pickle.loads(pickle.dumps(est)), copy.deepcopy(est), loaded):
        np.testing.assert_allclose(again.predict_proba(xv), want, atol=near)
        assert again.snapshot_weights_ == est.snapshot_weights_
        np.testing.assert_allclose(
            again.predict_proba_members(xv), est.predict_proba_members(xv), atol=near)
    assert list(loaded.snapshots) == [3, 6, 9, 12]
    loaded.save_model(str(tmp_path / "again"))
    np.testing.assert_allclose(
        MasaClassifier.load_model(str(tmp_path / "again")).predict_proba(xv), want, atol=near)
    assert not hasattr(clone(est), "snapshot_weights_")
    np.testing.assert_array_equal(
        clone(est).fit(x, y, eval_set=[(xv, yv)]).predict_proba(xv), want)


@pytest.mark.parametrize("n_ens", [1, 2])
def test_a_directory_from_before_the_option_loads(tmp_path, data, n_ens):
    x, y, xv, yv = data
    est = MasaClassifier(**_KW, n_ens=n_ens, early_stopping_rounds="cycle")
    est.fit(x, y, eval_set=[(xv, yv)]).save_model(str(tmp_path / "m"))
    weights = torch.load(tmp_path / "m" / "model_state.pt", weights_only=True)
    assert "snapshots" not in weights
    manifest = json.loads((tmp_path / "m" / "manifest.json").read_text())
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    assert loaded.snapshot_weights_ is None and loaded.early_stopping_rounds == "cycle"
    np.testing.assert_array_equal(loaded.predict_proba(xv), est.predict_proba(xv))
    del manifest["params"]["snapshots"], manifest["fitted"]["snapshot_weights"]
    (tmp_path / "m" / "manifest.json").write_text(json.dumps(manifest))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(xv), est.predict_proba(xv))


def test_a_pickle_from_before_the_option_predicts(data):
    x, y, xv, yv = data
    est = MasaClassifier(**_KW, n_ens=2).fit(x, y)
    want = est.predict_proba(xv)
    for name in ("snapshots", "snapshot_weights_", "_snapshot_models"):
        del vars(est)[name]
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).predict_proba(xv), want)


# --------------------------------------------------------------------- #
# Together with other options
# --------------------------------------------------------------------- #
def test_what_does_not_work_says_so(data):
    x, y, xv, yv = data
    fit = dict(eval_set=[(xv, yv)], callbacks=[lambda info: pytest.fail("trained")])
    with pytest.raises(ValueError, match="snapshots requires eval_set"):
        MasaClassifier(**_KW, snapshots="cycles").fit(x, y)
    with pytest.raises(ValueError, match="epoch_selection='member'"):
        MasaClassifier(**_KW, snapshots="cycles", epoch_selection="ensemble", n_ens=2,
                       ens_mode="vectorized").fit(x, y, **fit)
    with pytest.raises(ValueError, match="'cycle' or None, got 'cycles'"):
        MasaClassifier(**_KW, early_stopping_rounds="cycles").fit(x, y, **fit)
    for stops, member in ((dict(stop_epoch=9), 0),
                          (dict(n_ens=2, member_params=[{}, {"stop_epoch": 9}]), 1)):
        with pytest.raises(ValueError, match=f"snapshots.*member {member} .*stop_epoch=9"):
            MasaClassifier(**_KW, **stops, snapshots=[10, 20]).fit(x, y, **fit)
    with pytest.raises(ValueError, match="RealPack.*snapshots=None"):
        RealPackClassifier(MasaClassifier(**_KW, snapshots="cycles"), n_members=2, top_k=1).fit(
            x, y, **fit)


def test_refit_repeats_the_best_epoch_only(data):
    x, y, xv, yv = data
    est = MasaClassifier(**_KW, snapshots="cycles").fit(x, y, eval_set=[(xv, yv)])
    with pytest.raises(ValueError, match="snapshots=None"):
        est.refit(x, y)
    want = MasaClassifier(**_KW, stop_epoch=est.best_iteration_ + 1).fit(x, y).predict_proba(xv)
    mixture = est.predict_proba(xv)
    again = est.set_params(snapshots=None).refit(x, y)
    np.testing.assert_array_equal(again.predict_proba(xv), want)
    np.testing.assert_array_equal(est.predict_proba(xv), mixture)  # the fitted model stays
    cycle = MasaClassifier(**_KW, early_stopping_rounds="cycle").fit(x, y, eval_set=[(xv, yv)])
    want = MasaClassifier(**_KW, stop_epoch=cycle.best_iteration_ + 1).fit(x, y)
    np.testing.assert_array_equal(cycle.refit(x, y).predict_proba(xv), want.predict_proba(xv))


def test_a_subclass_that_fixes_the_option_can_be_refit(data):
    class Mixed(MasaClassifier):
        def __init__(self, *, restore_best=False, early_stopping_rounds=None, batch_size=32,
                     stop_epoch=None):
            super().__init__(**{**_KW, "batch_size": batch_size}, restore_best=restore_best,
                             early_stopping_rounds=early_stopping_rounds, stop_epoch=stop_epoch,
                             snapshots="cycles", validation_fraction=0.3)

    x, y, xv, _ = data
    est = Mixed().fit(x, y)
    with pytest.raises(ValueError, match=r"set_params\(snapshots=None\).*model\.snapshots = None"):
        est.refit(x, y)
    est.snapshots = None
    want = MasaClassifier(**_KW, stop_epoch=est.best_iteration_ + 1).fit(x, y)
    np.testing.assert_array_equal(est.refit(x, y).predict_proba(xv), want.predict_proba(xv))


def test_one_member_has_no_common_epoch_to_choose(data):
    x, y, xv, yv = data
    a, b = (
        MasaClassifier(**_KW, snapshots="cycles", epoch_selection=how).fit(
            x, y, eval_set=[(xv, yv)])
        for how in ("member", "ensemble")
    )
    assert a.snapshot_weights_ == b.snapshot_weights_


def test_holds_out_validation_rows_like_restore_best(data):
    x, y, xv, _ = data
    kw = dict(**_KW, validation_fraction=0.3)
    est = MasaClassifier(**kw, snapshots="cycles").fit(x, y)
    best = MasaClassifier(**kw, restore_best=True).fit(x, y)
    assert est.evals_result_ == best.evals_result_ and est.best_iteration_ == best.best_iteration_


def test_init_model_starts_from_the_best_epoch(data):
    x, y, xv, yv = data
    first = MasaClassifier(**_KW, snapshots="cycles").fit(x, y, eval_set=[(xv, yv)])
    assert len(first.snapshot_weights_[0]) > 1
    best = MasaClassifier(**_KW, restore_best=True).fit(x, y, eval_set=[(xv, yv)])
    a, b = (
        MasaClassifier(**_KW, snapshots="cycles").fit(x, y, eval_set=[(xv, yv)], init_model=start)
        for start in (first, best)
    )
    np.testing.assert_array_equal(a.predict_proba(xv), b.predict_proba(xv))


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_a_member_that_diverges(data, mode):
    x, y, xv, yv = data
    est = MasaClassifier(
        **{**_KW, "batch_size": None}, optimizer="sgd", n_ens=3, ens_mode=mode,
        snapshots="cycles",
        member_params=[{}, {"learning_rate": 1e30}, {"random_state": 5}],
    )
    est._tolerate_divergence = True
    est.fit(x, y, eval_set=[(xv, yv)])
    assert [r.diverged for r in est._member_results] == [False, True, False]
    usual, lost, other = est.snapshot_weights_
    assert sum(usual.values()) == pytest.approx(1) and sum(other.values()) == pytest.approx(1)
    # A loop puts the initial weights back. Trained together, a member keeps what it had.
    assert 1 in lost if mode == "vectorized" else lost == {}
    members = est.predict_proba_members(xv)
    assert np.isfinite(members).all()
    np.testing.assert_allclose(members.mean(axis=1), est.predict_proba(xv), atol=1e-6)


def test_several_devices(data, monkeypatch):
    x, y, xv, yv = data
    kw = {**_KW, "n_ens": 2, "snapshots": "cycles"}
    alone = MasaClassifier(**kw).fit(x, y, eval_set=[(xv, yv)])
    monkeypatch.setattr(
        sklearn_mod, "resolve_device_plan", lambda device, n: [torch.device("cpu")] * n)
    sharded = MasaClassifier(**kw).fit(x, y, eval_set=[(xv, yv)])
    assert sharded.snapshot_weights_ == alone.snapshot_weights_
    np.testing.assert_array_equal(sharded.predict_proba(xv), alone.predict_proba(xv))
    # Networks that stayed on several GPUs predict in a thread per GPU.
    devices = itertools.cycle([torch.device("cuda", 0), torch.device("cuda", 1)])
    monkeypatch.setattr(sklearn_mod, "module_device", lambda net: next(devices))
    seen = []

    def grouped(nets, data: TabularData, *args, **kwargs):
        seen.append(len(nets))
        return predict_members_grouped(nets, data, *args, **kwargs)

    monkeypatch.setattr("masamlp.core.parallel.predict_members_grouped", grouped)
    sharded.device = "auto"
    np.testing.assert_allclose(sharded.predict_proba(xv), alone.predict_proba(xv), atol=1e-6)
    assert seen == [sum(map(len, alone.snapshot_weights_))]
