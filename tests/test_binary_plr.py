"""Compare the table-specific shortcut with ordinary, unrestricted forward calls."""
from pathlib import Path

import numpy as np
import pytest
import torch

from masamlp import MasaRegressor
from masamlp.core import trainer
from masamlp.models.base import FeatureEmbedding
from masamlp.models.realmlp import RealMLPNet


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("kind", ["pbld", "plr", "pl", "plr-lite"])
@pytest.mark.parametrize("position", ["input", "first_layer"])
def test_binary_plr_gradients(kind, position, dtype):
    torch.manual_seed(75)
    x = torch.randn(97, 6, dtype=dtype)
    x[:, 1::2] = torch.where(x[:, 1::2] > 0, -2.5, 1.25)
    cats = torch.randint(0, 4, (len(x), 1))
    emb = FeatureEmbedding(6, [4], kind, d_num_embedding=4, num_scaling=True,
                           num_embedding_idx=[0, 1, 3, 4, 5])
    net = RealMLPNet(emb, 2, [12], scale_position=position, linear_skip_idx=[1, 2],
                     zero_init_output=False).to(dtype)
    if emb.scaling is not None:
        with torch.no_grad():
            emb.scaling.scale[1] = 0  # distinct inputs still give distinct scale gradients
            emb.scaling.scale[3] = -1.5
    probe = torch.randn(97, 2, dtype=dtype)

    def run(**kwargs):
        out = net(x, cats, **kwargs)
        grads = torch.autograd.grad(out, tuple(net.parameters()), probe)
        return out, *grads

    expected = run()
    kwargs = trainer._plr_kwargs(net, x, x.device)
    assert kwargs
    actual = run(**kwargs)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, **(
            dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=1e-12, rtol=1e-12)
        ))
    assert not trainer._plr_kwargs(net, x.requires_grad_(), x.device)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_binary_fit_and_new_values(mode, monkeypatch):
    x = np.tile([[-3., 1.], [2., 0.], [-3., 0.], [2., 1.]], (32, 1))
    y = x.sum(axis=1)
    test = x.copy()
    test[-2:] = [[np.nan, 0.], [4., 1.]]
    settings = dict(model="realmlp", num_embedding="pbld", numeric_scaler="standard",
                    model_params=dict(hidden_sizes=[8], d_num_embedding=4, zero_init_output=False),
                    device="cpu", n_epochs=2, batch_size=32, n_ens=2, ens_mode=mode,
                    random_state=7, eval_batch_size=32)
    calls = []
    original = RealMLPNet.forward

    def track(self, *args, **kwargs):
        if kwargs:
            calls.append(self.training)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RealMLPNet, "forward", track)
    model = MasaRegressor(**settings).fit(x, y, eval_set=[(test, y)])
    assert True in calls
    calls.clear()
    pred = model.predict(test)
    assert False in calls
    monkeypatch.setattr(RealMLPNet, "forward", lambda self, *args, **kw: original(self, *args))
    np.testing.assert_allclose(pred, model.predict(test), atol=1e-6)
    reference = MasaRegressor(**settings).fit(x, y, eval_set=[(test, y)])
    np.testing.assert_allclose(pred, reference.predict(test), atol=1e-5)


def test_load_binary_pbld_019():
    # Saved with tag v0.19.0. Both references are its predict() outputs.
    model = MasaRegressor.load_model(str(Path(__file__).parent / "fixtures/realmlp-0.19"))
    x = np.tile([[-3., 1.], [2., 0.], [-3., 0.], [2., 1.]], (32, 1))
    np.testing.assert_allclose(model.predict(x)[:4],
                               [0.51256161, 0.62140962, 0.41963996, 1.08020572], atol=1e-6)
    x[-4:] = [[np.nan, 0.], [2., 1.], [4., 0.], [-3., 1.]]
    np.testing.assert_allclose(model.predict(x)[-4:],
                               [0.60337626, 1.08020572, 0.51568832, 0.51256161], atol=1e-6)


def test_late_third_value_and_rare_flag():
    net = RealMLPNet(FeatureEmbedding(3, [], "pbld"), 1, [4])
    x = torch.ones(8200, 3)
    x[2, 0] = 2
    x[-1, 0] = 3
    x[-1, 1] = -1
    plan = trainer._plr_kwargs(net, x, x.device)["binary"]
    assert plan.source.tolist() == [1]
    x[-1, 1] = 1
    assert not trainer._plr_kwargs(net, x, x.device)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
@pytest.mark.parametrize("option", ["amp", "batch_transform"])
def test_preserve_autocast_and_transformed_batches(mode, option, monkeypatch):
    # Extra autocast projections can round twice. Augmentation can create new values.
    x = np.tile([[-3., 1.], [2., 0.], [-3., 0.], [2., 1.]], (16, 1))
    calls = []
    original = RealMLPNet.forward

    def track(self, *args, **kwargs):
        calls.append("binary" in kwargs)
        return original(self, *args, **kwargs)

    def shift(batch):
        batch.x_num += 0.25
        return batch

    monkeypatch.setattr(RealMLPNet, "forward", track)
    settings = dict(amp=True) if option == "amp" else dict(batch_transform=shift)
    MasaRegressor(model="realmlp", num_embedding="pbld", numeric_scaler="standard",
                  model_params=dict(hidden_sizes=[8]), device="cpu", n_epochs=1,
                  n_ens=2, ens_mode=mode, random_state=7, **settings).fit(x, x.sum(axis=1))
    assert calls and not any(calls)


def test_vectorized_forward_and_gradients_match_individual_members():
    torch.manual_seed(8)
    nets = [
        RealMLPNet(FeatureEmbedding(6, [], "pbld", d_num_embedding=4, num_scaling=True),
                   2, [12], scale_position="first_layer", zero_init_output=False).double()
        for _ in range(2)
    ]
    x = torch.randn(97, 6, dtype=torch.float64)
    x[:, 1::2] = x[:, 1::2].sign()
    cats = torch.empty(len(x), 0, dtype=torch.long)
    probe = torch.randn(2, len(x), 2, dtype=x.dtype)
    params, buffers = torch.func.stack_module_state(nets)
    kwargs = trainer._plr_kwargs(nets[0], x, x.device)

    def call(p, b):
        return torch.func.functional_call(nets[0], (p, b), (x, cats), kwargs)

    out = torch.vmap(call)(params, buffers)
    grads = torch.autograd.grad(out, tuple(params.values()), probe)
    for i, net in enumerate(nets):
        expected = net(x, cats)
        reference = torch.autograd.grad(expected, tuple(net.parameters()), probe[i])
        torch.testing.assert_close(out[i], expected, atol=1e-12, rtol=1e-12)
        for g, ref in zip(grads, reference, strict=True):
            torch.testing.assert_close(g[i], ref, atol=1e-12, rtol=1e-12)


def test_zero_width_pl_preserves_bypass():
    emb = FeatureEmbedding(2, [], "pl", d_num_embedding=0, num_embedding_idx=[0])
    net = RealMLPNet(emb, 1, [4], zero_init_output=False)
    x = torch.tensor([[0., 1.], [1., 2.], [0., 3.]])
    cats = torch.empty(len(x), 0, dtype=torch.long)
    expected = net(x, cats)
    torch.testing.assert_close(net(x, cats, **trainer._plr_kwargs(net, x, x.device)), expected)
