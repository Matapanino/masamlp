"""fit(checkpoint_dir=...): an interrupted fit continues to the same model."""

from __future__ import annotations

import ast
import dataclasses
import functools
import logging
import os
import random
import re
import subprocess
import sys
import types
import typing

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from masamlp import MasaClassifier, MasaRegressor, MasaSurvival, RealPackClassifier, make_metric
from masamlp.core.checkpoint import FitCheckpoint, fingerprint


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
    # The counts live in a module, which a checkpoint identifies by name only.
    calls = types.ModuleType("calls")
    calls.n, calls.stop_at = 0, stop_at

    def brier(y_true, p):
        calls.n += 1
        if calls.stop_at is not None and calls.n > calls.stop_at:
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
        return est, calls.n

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


@pytest.mark.parametrize("ens", [{}, dict(n_ens=2, ens_mode="vectorized")])
def test_another_device_keeps_its_own_kernel(tmp_path, data, monkeypatch, ens):
    """``device`` may change between the calls, and only a CPU always takes the fused one."""
    from masamlp.core import ensemble, trainer

    x, y, *_ = data
    params = {**_KW, **ens, "optimizer": "adam"}
    MasaClassifier(**params).fit(
        x, y, checkpoint_dir=tmp_path, callbacks=[lambda info: info.epoch == 1])
    make, made = trainer._make_optimizer, []

    def of_another_device(*args, **kwargs):
        made.append(make(*args, **kwargs))
        for group in made[-1].param_groups:
            group["fused"] = None
        return made[-1]

    for module in (trainer, ensemble):
        monkeypatch.setattr(module, "_make_optimizer", of_another_device)
    MasaClassifier(**params).fit(x, y, checkpoint_dir=tmp_path)
    assert [group["fused"] for group in made[0].param_groups] == [None] * len(made[0].param_groups)
    steps = {float(s["step"]) for s in made[0].state.values()}
    assert steps == {3 * _KW["n_epochs"]}  # it continued


def test_the_files_of_all_members_are_checked_before_one_is_trained(tmp_path, data):
    x, y, xv, yv = data
    kw = dict(eval_set=[(xv, yv)], checkpoint_dir=tmp_path)
    MasaClassifier(**_KW, n_ens=2).fit(x, y, **kw)
    (tmp_path / "member000.pt").unlink()
    with pytest.raises(ValueError, match="member001.pt belongs to another fit"):
        MasaClassifier(**_KW, n_ens=2).fit(x[1:], y[1:], **kw,
                                          callbacks=[lambda _: pytest.fail("trained")])


def test_devices_that_train_at_the_same_time_check_all_files_first(tmp_path, data, monkeypatch):
    """Else one of them would begin the wrong fit while the other finds that it is wrong."""
    from masamlp.core.checkpoint import FitCheckpoint

    x, y, xv, yv = data
    kw, read = dict(eval_set=[(xv, yv)], checkpoint_dir=tmp_path), []
    MasaClassifier(**_KW, n_ens=2).fit(x, y, **kw)
    load = FitCheckpoint.load
    monkeypatch.setattr(FitCheckpoint, "load",
                        lambda self: read.append(self.path.name) or load(self))
    est = MasaClassifier(**_KW, n_ens=2)
    est.fit(x, y, **kw)
    assert read[:2] == ["member000.pt", "member001.pt"]


def test_a_file_that_a_vectorized_fit_does_not_read_is_no_error(tmp_path, data):
    x, y, xv, yv = data
    kw = dict(eval_set=[(xv, yv)], checkpoint_dir=tmp_path)
    MasaClassifier(**_KW, n_ens=2, ens_mode="loop").fit(x, y, **kw)
    (tmp_path / "member000.pt").unlink()
    MasaClassifier(**_KW, n_ens=2, ens_mode="vectorized").fit(x, y, **kw)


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


def test_a_target_in_another_unit_is_another_fit(tmp_path, data):
    """The network learns from the scaled target, which is the same for y and y + 4."""
    x, y, xv, yv = data
    time = np.arange(1.0, len(y) + 1)
    survival = {k: v for k, v in _KW.items() if k != "batch_size"}
    for name, est, target, other in [
        ("mean", MasaRegressor(**_KW), y, y + 4),
        ("unit", MasaRegressor(**_KW), x[:, :2], 3 * x[:, :2]),
        ("time", MasaSurvival(**survival), (time, y), (time + 100, y)),
    ]:
        est.fit(x, target, checkpoint_dir=tmp_path / name)
        with pytest.raises(ValueError, match="another fit"):
            est.fit(x, other, checkpoint_dir=tmp_path / name)


def test_the_folder_stays_when_the_program_moves(tmp_path, data, monkeypatch):
    x, y, xv, yv = data
    (tmp_path / "other").mkdir()
    monkeypatch.chdir(tmp_path)
    move = [lambda info: os.chdir(tmp_path / "other")]
    MasaClassifier(**_KW).fit(x, y, checkpoint_dir="run", callbacks=move)
    assert (tmp_path / "run" / "member000.pt").exists() and not os.path.exists("run")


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
    assert not list(tmp_path.glob("*.tmp"))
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


def _weighted(y, raw, positive=1.0):
    loss = F.binary_cross_entropy_with_logits(raw[:, 0], y[:, 0], reduction="none")
    return torch.where(y[:, 0] > 0.5, positive, 1.0) * loss


def _factory(positive):
    return lambda y, raw: _weighted(y, raw, positive)


class _Loss:
    def __init__(self, weights):
        self.weights = weights

    def __call__(self, y, raw):
        return _weighted(y, raw, self.weights[1])


def _cell(body, **names):
    """The function ``f`` that a notebook cell with this text defines."""
    scope = {"np": np, "_weighted": _weighted, "__name__": "__main__", **names}
    exec(body, scope)
    return scope["f"]


_LOSS = "def f(y, raw):\n    return "
CHANGED_LOSSES = {
    "body": lambda v: _cell(f"{_LOSS}_weighted(y, raw, {v})"),
    "global": lambda v: _cell(f"{_LOSS}_weighted(y, raw, POSITIVE)", POSITIVE=v),
    "helper": lambda v: _cell(f"{_LOSS}helper(y, raw)",
                              helper=_cell(f"{_LOSS}_weighted(y, raw, {v})")),
    "nested": lambda v: _cell(f"{_LOSS}(lambda: _weighted(y, raw, {v}))()"),
    "partial": lambda v: functools.partial(_weighted, positive=v),
    "closure": _factory,
    "attribute": lambda v: _Loss([1.0, v]),
    "array": lambda v: _Loss(np.r_[1.0, v, np.zeros(5000)]),
    "method": lambda v: _Loss([1.0, v]).__call__,
}


@pytest.mark.parametrize("name", CHANGED_LOSSES)
def test_an_edited_loss_is_another_fit(tmp_path, data, name):
    x, y, xv, _ = data
    kw = {**_KW, "n_epochs": 2}
    make = CHANGED_LOSSES[name]
    est = MasaClassifier(**kw, objective=make(1.0)).fit(x, y, checkpoint_dir=tmp_path)
    # Defined again without a change, it is the same loss.
    same = MasaClassifier(**kw, objective=make(1.0)).fit(x, y, checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(same.predict_proba(xv), est.predict_proba(xv))
    with pytest.raises(ValueError, match="another fit"):
        MasaClassifier(**kw, objective=make(9.0)).fit(x, y, checkpoint_dir=tmp_path)


def test_an_edited_metric_or_class_is_another_fit(tmp_path, data):
    x, y, xv, yv = data
    kw = {**_KW, "n_epochs": 2, "restore_best": True}

    def fit(folder, **options):
        est = MasaClassifier(**{**kw, **options})
        return est.fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=tmp_path / folder)

    def metric(sign):
        body = f"def f(y, p):\n    return {sign}np.mean((y - p) ** 2)"
        return make_metric(_cell(body), minimize=True)

    fit("metric", eval_metric=metric(""))
    with pytest.raises(ValueError, match="another fit"):
        fit("metric", eval_metric=metric("-"))

    def loss(factor):
        def call(self, y, raw):
            return factor * _weighted(y, raw)

        return type("Loss", (), {"__call__": call, "__module__": "__main__"})()

    fit("class", objective=loss(1.0))
    fit("class", objective=loss(1.0))
    with pytest.raises(ValueError, match="another fit"):
        fit("class", objective=loss(2.0))


def test_the_same_code_has_the_same_fingerprint_in_every_process():
    code = """
import logging, numpy as np, torch
from masamlp import make_metric, make_objective
from masamlp.core.checkpoint import fingerprint
log, NAMES, SCALE = logging.getLogger("x"), {"a", "b", "c", "d"}, np.float32(2)
def helper(p): return p * SCALE
class Loss(torch.nn.Module):
    kinds = frozenset(["u", "v", "w"])
    def forward(self, y, raw): return helper(raw[:, 0]) + len(NAMES)
def score(y, p):
    log.debug("score"); return float(np.mean(helper(p)))
settings = {"objective": make_objective(Loss()),
            "eval_metric": make_metric(score, minimize=True),
            "compiled": torch.compile(helper), "module": torch.compile(Loss())}
print(sorted(fingerprint(settings, []).items(), key=repr))
"""
    processes = [
        subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                         env={**os.environ, "PYTHONHASHSEED": str(seed)})
        for seed in (1, 2)
    ]
    runs = [process.communicate()[0] for process in processes]
    assert runs[0] == runs[1] and len(runs[0]) > 20


def test_library_objects_are_told_apart_by_name_not_by_contents():
    def mark(value):
        return fingerprint({"f": lambda y, p: value}, [])

    functions = [np.log, np.exp, np.mean, np.median, torch.relu, torch.sigmoid, F.gelu, len, max]
    settings = [torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(w)) for w in (1.0, 2.0)]
    settings += [np.dtype("f4"), np.dtype("f8"), torch.float32, {1, 2}, {1, 3}, range(3), 1j,
                 pd.DataFrame({"a": [1, 2]}), pd.DataFrame({"a": [1, 3]}),
                 pd.DataFrame({"b": [1, 2]}), types.SimpleNamespace(a=[1]),
                 types.SimpleNamespace(a=[2])]
    marks = [mark(value) for value in [*functions, *settings]]
    assert all(a != b for i, a in enumerate(marks) for b in marks[:i])
    logger = logging.getLogger("masamlp-test")
    before = mark(logger)
    logger.addHandler(logging.NullHandler())
    assert mark(logger) == before
    loop: list = []
    loop.append(lambda: loop)  # refers to itself
    mark(loop[0])


def test_renamed_columns_are_another_fit_only_when_names_matter(tmp_path, data):
    x, y, *_ = data
    before = pd.DataFrame(x, columns=["a", "b", "c", "d"])
    after = before.set_axis(["b", "a", "c", "d"], axis=1)
    kw = {**_KW, "n_epochs": 2}
    MasaClassifier(**kw).fit(before, y, checkpoint_dir=tmp_path / "plain")
    MasaClassifier(**kw).fit(after, y, checkpoint_dir=tmp_path / "plain")
    towers = {"hidden_sizes": [8], "tower_groups": [["a"], ["b", "c", "d"]]}
    for name, options in {
        "embedding": {**kw, "num_embedding": "pbld", "num_embedding_cols": ["a"]},
        "skip": {**kw, "linear_skip_cols": ["a"]},
        "towers": {**kw, "model_params": towers},
    }.items():
        MasaClassifier(**options).fit(before, y, checkpoint_dir=tmp_path / name)
        with pytest.raises(ValueError, match="another fit"):
            MasaClassifier(**options).fit(after, y, checkpoint_dir=tmp_path / name)


def test_numpy_and_python_random_numbers_continue(tmp_path, data):
    x, y, xv, yv = data

    def noisy(y, raw):
        return _weighted(y, raw) * (np.random.rand() + random.random())

    def fit(stop_at=None, folder=None):
        est = MasaClassifier(**_KW, objective=noisy, eval_metric=_metric(stop_at)[0])
        return est.fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=folder)

    whole = fit().predict_proba(xv)
    with pytest.raises(_Interrupt):
        fit(4, tmp_path)
    np.testing.assert_array_equal(fit(None, tmp_path).predict_proba(xv), whole)


def test_a_schedule_value_that_builds_on_the_last_one_continues(tmp_path, data):
    """The state holds it. Going on must not count one step twice."""
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Cooling(torch.nn.Module):
        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding, self.output_layer = embedding, torch.nn.Linear(embedding.d_out, out_dim)
            self.register_buffer("heat", torch.ones(()))

        def set_schedule_t(self, t):
            self.heat.mul_(0.9)

        def forward(self, x_num, x_cat):
            return self.output_layer(self.embedding(x_num, x_cat)) * (0.1 + self.heat)

    x, y, xv, yv = data
    register_model("cooling")(Cooling)
    try:
        kw = dict(_KW, model="cooling", model_params=None, n_epochs=4, batch_size=None)
        whole = MasaClassifier(**kw, eval_metric=_metric()[0]).fit(x, y, eval_set=[(xv, yv)])
        fit = dict(eval_set=[(xv, yv)], checkpoint_dir=tmp_path)
        with pytest.raises(_Interrupt):
            MasaClassifier(**kw, eval_metric=_metric(2)[0]).fit(x, y, **fit)
        again = MasaClassifier(**kw, eval_metric=_metric()[0]).fit(x, y, **fit)
        read = MasaClassifier(**kw, eval_metric=_metric()[0]).fit(x, y, **fit)
        assert float(whole.models_[0].heat) == pytest.approx(0.9**4)
        for est in (again, read):
            np.testing.assert_array_equal(est.predict_proba(xv), whole.predict_proba(xv))
    finally:
        del _MODEL_REGISTRY["cooling"]


def test_a_file_that_the_system_does_not_give_is_not_called_damaged(tmp_path, data, monkeypatch):
    """Its owner would delete a good one."""
    x, y, *_ = data
    MasaClassifier(**_KW).fit(x, y, checkpoint_dir=tmp_path)

    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(torch, "load", denied)
    with pytest.raises(PermissionError):
        MasaClassifier(**_KW).fit(x, y, checkpoint_dir=tmp_path)


def test_an_unreadable_file_is_named(tmp_path, data):
    x, y, *_ = data
    for content in (b"", b"not a checkpoint"):
        (tmp_path / "member000.pt").write_bytes(content)
        with pytest.raises(ValueError, match="member000.pt.*delete"):
            MasaClassifier(**_KW).fit(x, y, checkpoint_dir=tmp_path)


def test_unseeded_candidates_cannot_resume(tmp_path, data):
    x, y, *_ = data
    kw = {**_KW, "model": "tabr", "model_params": {"d_main": 8, "context_size": 4},
          "n_epochs": 1, "candidate_budget": 40, "random_state": None}
    with pytest.raises(ValueError, match="random_state"):
        MasaClassifier(**kw).fit(x, y, checkpoint_dir=tmp_path)
    MasaClassifier(**kw).fit(x, y)


def _wrapped(kind):
    """A metric whose code ``sign`` sits behind something the standard library made."""
    def make(sign):
        helper = _cell(f"def f(p):\n    return {sign}p")
        if kind == "lru_cache":
            cached = functools.lru_cache(_cell(f"def f():\n    return {sign}1.0"))
            return _cell("def f(y, p):\n    return np.mean(p) * cached()", cached=cached)
        if kind == "vectorize":
            return _cell("def f(y, p):\n    return np.mean(v(p))", v=np.vectorize(helper))
        if kind == "jit":  # numba.njit returns a library object that keeps py_func
            jit = types.new_class("Dispatcher", (), {}, lambda ns: ns.update(
                __module__="scipy.special", __call__=lambda self, *a: self.py_func(*a)))()
            jit.py_func = _cell(f"def f(y, p):\n    return {sign}np.mean(p)")
            return _cell("def f(y, p):\n    return jit(y, p)", jit=jit)
        base = {"slots": object, "named_tuple": typing.NamedTuple, "cached_property": object}[kind]
        body = {
            "slots": f"class C:\n __slots__ = ('w',)\n def go(self, p): return {sign}np.mean(p)",
            "named_tuple": "class C(base):\n w: float = 1.0\n"
                           f" def go(self, p): return {sign}np.mean(p)",
            "cached_property": "class C:\n @functools.cached_property\n"
                               f" def w(self): return {sign}1.0\n"
                               " def go(self, p): return self.w * np.mean(p)",
        }[kind]
        scope = {"np": np, "base": base, "functools": functools, "__name__": "__main__"}
        exec(body + "\nc = C()\ndef f(y, p):\n    return c.go(p)", scope)
        return scope["f"]
    return make


@pytest.mark.parametrize(
    "kind", ["lru_cache", "vectorize", "jit", "slots", "named_tuple", "cached_property"]
)
def test_an_edit_behind_a_wrapper_is_noticed(kind):
    make = _wrapped(kind)
    assert fingerprint({"eval_metric": make("")}, []) == fingerprint({"eval_metric": make("")}, [])
    assert fingerprint({"eval_metric": make("")}, []) != fingerprint({"eval_metric": make("-")}, [])


def test_values_of_slots_and_named_tuples_are_compared():
    @dataclasses.dataclass(slots=True)
    class Settings:
        gamma: float

    class Pair(typing.NamedTuple):
        gamma: float

    for make in (Settings, Pair):
        marks = [fingerprint({"objective": functools.partial(_weighted, positive=make(g))}, [])
                 for g in (1.0, 1.0, 2.0)]
        assert marks[0] == marks[1] != marks[2]


def test_the_error_names_what_differs(tmp_path, data):
    x, y, *_ = data
    kw = {**_KW, "n_epochs": 1}
    loss = functools.partial(_cell, f"{_LOSS}_weighted(y, raw, GAMMA)")
    MasaClassifier(**kw, objective=loss(GAMMA=2.0)).fit(x, y, checkpoint_dir=tmp_path)
    for change, target, match in [
        ({"learning_rate": 0.01}, y, r"learning_rate \(0.03 -> 0.01\)"),
        ({"model_params": {"hidden_sizes": [8]}}, y, r"model_params.hidden_sizes"),
        ({}, 1 - y, "the training data"),
        ({"objective": loss(GAMMA=3.0)}, y, r"objective.*GAMMA \(2.0 -> 3.0\)"),
    ]:
        est = MasaClassifier(**{**kw, "objective": loss(GAMMA=2.0), **change})
        with pytest.raises(ValueError, match=match):
            est.fit(x, target, checkpoint_dir=tmp_path)


def test_values_that_do_not_matter_can_be_ignored_by_name(tmp_path, data):
    x, y, xv, yv = data

    def fit(history, scale=1.0, stop_at=None, **options):
        def score(y_true, p):
            history.append(len(history))
            if stop_at is not None and len(history) > stop_at:
                raise _Interrupt
            return scale * float(np.mean((y_true - p) ** 2))

        est = MasaClassifier(**_KW, eval_metric=make_metric(score, minimize=True))
        return est.fit(x, y, eval_set=[(xv, yv)], **options)

    whole = fit([]).predict_proba(xv)
    history: list = []
    with pytest.raises(_Interrupt):
        fit(history, stop_at=4, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="checkpoint_ignore=.*history") as err:
        fit(history, checkpoint_dir=tmp_path)
    names = [n for n in re.findall(r"'([\w.]+)'", str(err.value)) if n.startswith("eval_metric")]
    assert any(name.endswith("history") for name in names)
    with pytest.raises(ValueError, match="scale"):
        fit(history, scale=2.0, checkpoint_dir=tmp_path, checkpoint_ignore=names)
    again = fit(history, checkpoint_dir=tmp_path, checkpoint_ignore=names)
    np.testing.assert_array_equal(again.predict_proba(xv), whole)
    with pytest.raises(ValueError, match="objective, eval_metric or .*learning_rate"):
        fit(history, checkpoint_dir=tmp_path, checkpoint_ignore=["learning_rate"])


def test_a_loss_with_trained_weights_continues_in_the_same_process(tmp_path, data):
    x, y, xv, yv = data

    class Scaled(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.log_scale = torch.nn.Parameter(torch.zeros(()))

        def forward(self, y_true, raw):
            return _weighted(y_true, raw * self.log_scale.exp()) + self.log_scale**2

    def fit(loss, stop_at=None, folder=None):
        est = MasaClassifier(**_KW, objective=loss, eval_metric=_metric(stop_at)[0])
        return est.fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=folder)

    whole = fit(Scaled()).predict_proba(xv)
    loss = Scaled()
    with pytest.raises(_Interrupt):
        fit(loss, 4, tmp_path)
    np.testing.assert_array_equal(fit(loss, None, tmp_path).predict_proba(xv), whole)


def _suggested(error):
    """The checkpoint_ignore that an error message recommends."""
    return ast.literal_eval(re.search(r"checkpoint_ignore=(\[.*?\])", str(error)).group(1))


def test_ignoring_a_metric_does_not_ignore_what_it_shares_with_the_loss(tmp_path, data):
    x, y, xv, yv = data

    def fit(gamma, started, ignore=()):
        config = types.SimpleNamespace(gamma=gamma, started=started)

        def loss(y_true, raw):
            weight = torch.where(y_true[:, 0] > 0.5, config.gamma, 1.0)
            return weight * F.binary_cross_entropy_with_logits(raw, y_true, reduction="none")[:, 0]

        def score(y_true, p):
            assert config.started
            return float(np.mean((y_true - p) ** 2))

        return MasaClassifier(**_KW, objective=loss, eval_metric=make_metric(score, minimize=True)
                              ).fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=tmp_path,
                                    checkpoint_ignore=ignore)

    fit(1.0, 100)
    with pytest.raises(ValueError, match="objective.config.gamma") as error:
        fit(9.0, 100, ["eval_metric"])
    with pytest.raises(ValueError, match="objective.config.started"):
        fit(1.0, 200, ["eval_metric"])
    fit(9.0, 100, ["eval_metric", *_suggested(error.value)])


def test_ignoring_one_name_does_not_ignore_what_is_reachable_from_it():
    def metric(top, note):
        config = {"top": top}
        log = types.SimpleNamespace(config=config, note=note)

        def score(y, p):
            return log, config

        return score

    before, after = (fingerprint({"eval_metric": metric(*args)}, []) for args in ((1, 1), (2, 1)))
    checkpoint = FitCheckpoint("file", after, ["eval_metric.log"])
    with pytest.raises(ValueError, match="another fit"):
        checkpoint._check_same_fit(before)
    noted = fingerprint({"eval_metric": metric(1, 2)}, [])
    FitCheckpoint("file", noted, ["eval_metric.log"])._check_same_fit(before)


def test_weights_that_the_fit_does_not_train_are_compared(tmp_path, data):
    def distill(seed):
        torch.manual_seed(seed)
        teacher = torch.nn.Linear(1, 1)  # requires_grad, like every new module

        def loss(y_true, raw):
            with torch.no_grad():
                soft = torch.sigmoid(teacher(y_true))
            return F.binary_cross_entropy_with_logits(raw, soft, reduction="none")[:, 0]

        return loss

    x, y = data[:2]
    MasaClassifier(**_KW, objective=distill(0)).fit(x, y, checkpoint_dir=tmp_path)
    MasaClassifier(**_KW, objective=distill(0)).fit(x, y, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="objective.teacher"):
        MasaClassifier(**_KW, objective=distill(1)).fit(x, y, checkpoint_dir=tmp_path)


def test_frozen_weights_of_a_loss_module_are_compared(tmp_path, data):
    class Distill(torch.nn.Module):
        def __init__(self, bias):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))
            self.teacher = torch.nn.Linear(1, 1).requires_grad_(False)
            self.teacher.weight.fill_(1.0)
            self.teacher.bias.fill_(bias)

        def forward(self, y_true, raw):
            soft = torch.sigmoid(self.teacher(y_true))
            loss = F.binary_cross_entropy_with_logits(raw * self.scale, soft, reduction="none")
            return loss[:, 0]

    x, y = data[:2]
    MasaClassifier(**_KW, objective=Distill(0.0)).fit(x, y, checkpoint_dir=tmp_path)
    MasaClassifier(**_KW, objective=Distill(0.0)).fit(x, y, checkpoint_dir=tmp_path)
    with pytest.raises(ValueError, match="objective.*teacher.*bias"):
        MasaClassifier(**_KW, objective=Distill(1.0)).fit(x, y, checkpoint_dir=tmp_path)


@pytest.mark.parametrize("mode", [{}, {"n_ens": 2, "ens_mode": "vectorized"}])
def test_other_metric_names_cannot_be_ignored(tmp_path, data, mode):
    x, y, xv, yv = data
    MasaClassifier(**_KW, **mode, eval_metric="auc").fit(
        x, y, eval_set=[(xv, yv)], checkpoint_dir=tmp_path)
    for metric in ("logloss", ["auc", "logloss"]):
        est = MasaClassifier(**_KW, **mode, eval_metric=metric)
        with pytest.raises(ValueError, match="metric names") as error:
            est.fit(x, y, eval_set=[(xv, yv)], checkpoint_dir=tmp_path,
                    checkpoint_ignore=["eval_metric"])
        assert "checkpoint_ignore" not in str(error.value)


def test_metrics_of_a_list_have_names_of_their_own(tmp_path, data):
    x, y, xv, yv = data

    def fit(stop, watch, names=("stop", "watch"), ignore=()):
        def precision(k):
            return lambda y_true, p: float(y_true[np.argsort(-p)[:k]].mean())

        metrics = [make_metric(precision(k), name=name, minimize=False)
                   for name, k in zip(names, (stop, watch), strict=True)]
        folder = tmp_path / names[1]
        return MasaClassifier(**_KW, restore_best=True, eval_metric=metrics).fit(
            x, y, eval_set=[(xv, yv)], checkpoint_dir=folder, checkpoint_ignore=ignore)

    for names in (("stop", "watch"), ("same", "same")):
        fit(5, 10, names)
        with pytest.raises(ValueError, match="another fit") as error:
            fit(5, 20, names)
        ignore = _suggested(error.value)
        fit(5, 20, names, ignore)
        with pytest.raises(ValueError, match="another fit"):
            fit(9, 20, names, ignore)


def test_the_choice_among_a_set_of_losses_is_compared():
    def pick(active):
        known, used = {_weighted, _factory}, active

        def loss(y, raw):
            return known, used

        return fingerprint({"objective": loss}, [])

    assert pick(_weighted) == pick(_weighted) != pick(_factory)


def test_a_large_table_is_one_name():
    def loss(shift, nested):
        table = {i: {"value": i + shift} if nested else i + shift for i in range(5000)}
        rows = list(table.values())
        return fingerprint({"objective": lambda y, raw: (table, rows)}, [])

    for nested in (False, True):
        assert len(loss(0, nested)) < 20
        assert loss(0, nested) == loss(0, nested) != loss(1, nested)
