"""The fused opt-in changes nothing on a CPU and preserves optimizer decay semantics."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from sklearn.base import clone

from masamlp import MasaClassifier, MasaRegressor
from masamlp.core.trainer import _make_optimizer


@pytest.mark.parametrize(
    "name,mode",
    [
        ("adamw", "auto"),
        ("adam", "auto"),
        ("adam", "decoupled"),
        ("adamw", "coupled"),
        ("sgd", "auto"),
    ],
)
def test_cpu_opt_in_preserves_parameters_and_state(name, mode):
    params = [
        torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3)) for _ in range(2)
    ]
    opts = [
        _make_optimizer(name, [{"params": [p]}], 0.01, 0.03, None, mode, fused=fused)
        for p, fused in zip(params, [False, True], strict=True)
    ]
    for step in range(4):
        for p, opt in zip(params, opts, strict=True):
            p.grad = torch.full_like(p, step + 0.25)
            opt.step()
        torch.testing.assert_close(params[0], params[1], rtol=0, atol=0)
        for key, val in opts[0].state[params[0]].items():
            torch.testing.assert_close(val, opts[1].state[params[1]][key], rtol=0, atol=0)


@pytest.mark.parametrize(
    "name,mode,expected",
    [
        ("adamw", "auto", "AdamW"),
        ("adam", "decoupled", "AdamW"),
        ("adam", "auto", "Adam"),
        ("adamw", "coupled", "Adam"),
        ("sgd", "auto", "SGD"),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda", "mps", "xla"])
@pytest.mark.parametrize("fused", [False, True])
def test_constructor_dispatch(monkeypatch, name, mode, expected, device, fused):
    constructors = {key: Mock() for key in ["Adam", "AdamW", "SGD"]}
    for key, constructor in constructors.items():
        monkeypatch.setattr(torch.optim, key, constructor)
    fake = SimpleNamespace(device=torch.device(device))
    _make_optimizer(name, [{"params": [fake]}], 0.01, 0.03, None, mode, fused=fused)
    kwargs = constructors[expected].call_args.kwargs
    one_kernel = device == "cpu" or (fused and device == "cuda")
    assert (kwargs.get("fused") is True) == (one_kernel and expected != "SGD")


@pytest.mark.parametrize("cls", [MasaClassifier, MasaRegressor])
@pytest.mark.parametrize("ens_mode,n_ens", [("loop", 1), ("vectorized", 2)])
def test_public_opt_in_cpu_fit_clone_roundtrip(cls, ens_mode, n_ens, tmp_path):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(32, 4)).astype("float32")
    y = (x[:, 0] > 0).astype(int) if cls is MasaClassifier else x[:, 0]
    kwargs = dict(
        model="tabm",
        model_params={"d": 8, "k": 2, "n_blocks": 1},
        n_epochs=2,
        batch_size=8,
        device="cpu",
        amp=False,
        random_state=5,
        ens_mode=ens_mode,
        n_ens=n_ens,
    )
    baseline = cls(**kwargs).fit(x, y)
    optimized = clone(cls(**kwargs, optimizer_fused=True)).fit(x, y)
    np.testing.assert_array_equal(baseline.predict(x), optimized.predict(x))
    for a, b in zip(baseline.models_, optimized.models_, strict=True):
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
    optimized.save_model(tmp_path / "model")
    restored = cls.load_model(tmp_path / "model")
    assert restored.optimizer_fused is True
    np.testing.assert_array_equal(optimized.predict(x), restored.predict(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("clip", [None, 1.0])
def test_cuda_fused_amp_skips_nonfinite_gradients(clip):
    p = torch.nn.Parameter(torch.ones(4, device="cuda"))
    opt = _make_optimizer("adamw", [{"params": [p]}], 0.01, 0.03, None, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    for finite in [True, False, True]:
        opt.zero_grad(set_to_none=True)
        loss = p.square().sum()
        scaler.scale(loss).backward()
        if not finite:
            p.grad[0] = float("inf")
        if clip is not None:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p], clip)
        before_p = p.detach().clone()
        before_state = copy.deepcopy(opt.state_dict())
        scaler.step(opt)
        scaler.update()
        if not finite:
            torch.testing.assert_close(p, before_p, rtol=0, atol=0)
            for key, value in before_state["state"][0].items():
                torch.testing.assert_close(opt.state[p][key], value, rtol=0, atol=0)
        else:
            assert not torch.equal(p, before_p)
            previous_step = (
                before_state["state"].get(0, {}).get("step", torch.zeros_like(opt.state[p]["step"]))
            )
            torch.testing.assert_close(opt.state[p]["step"], previous_step + 1)
