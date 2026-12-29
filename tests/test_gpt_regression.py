"""MasaRegressor(model="gpt"): a numeric label becomes a distribution over points."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaRegressor
from masamlp.generative import sample
from masamlp.models.gpt import TabularGPT, find_label_bins

_ANY = {
    "d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "n_orders": 4,
    "label_position": "any", "exact_numbers": True,
}
_KW = dict(
    model="gpt", model_params=_ANY, n_epochs=20, batch_size=32, learning_rate=3e-3,
    lr_scheduler="onecycle", grad_clip=1.0, device="cpu", amp=False, n_threads=2,
)


def _table(n=800, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "c": rng.choice(["x", "y"], n)})
    return X, 100 + 10 * X["a"].to_numpy() + 15 * (X["c"] == "y") + rng.normal(size=n)


def _bins(y, weight=None):
    y = torch.tensor(np.asarray(y, dtype=np.float32))[:, None]
    return find_label_bins(y, None if weight is None else torch.tensor(weight, dtype=torch.float32))


def test_bins_of_the_label():
    y = np.random.default_rng(0).normal(size=5000).astype(np.float32)
    edges, points = _bins(y)
    assert len(points) == 64 == len(edges) + 1
    code = np.searchsorted(np.float32(edges), y, side="right")
    assert np.bincount(code).min() >= 5000 // 64 - 1
    np.testing.assert_allclose(points[1:-1], pd.Series(y).groupby(code).mean()[1:-1], atol=1e-6)
    assert [points[0], points[-1]] == [y.min(), y.max()]
    assert len(_bins(y[:900])[1]) == 30  # a small table supports fewer
    # Weighted means; rows without weight are not looked at.
    edges, points = _bins([0, 0, 1, 1, 99], [1, 1, 1, 3, 0])
    assert (edges, points) == ([1.0], [0.0, 1.0])
    weight = np.r_[np.ones(501), 3, np.ones(500)]
    edges, points = _bins(np.r_[np.zeros(500), 4, 6, np.full(500, 9)], weight)
    assert (edges, points) == ([4.0, 9.0], [0.0, 5.5, 9.0])  # the zeros keep a bin to themselves
    assert _bins(np.full(10, 2.5)) == [[], [2.5]]


def test_a_weight_counts_as_that_many_rows():
    rng = np.random.default_rng(0)
    y, weight = rng.lognormal(size=5000), rng.integers(1, 4, 5000)
    (edges, points), (edges2, points2) = _bins(y, weight), _bins(np.repeat(y, weight))
    assert edges == edges2 and len(points) == 64
    np.testing.assert_allclose(points, points2, rtol=1e-12)


@pytest.mark.parametrize("draw", ["normal", "lognormal", "exponential"])
def test_the_target_of_a_label_averages_to_the_label(draw):
    """The best a network can do is to predict its targets, and that loses nothing."""
    y = np.float32(getattr(np.random.default_rng(0), draw)(size=300))
    bins = _bins(y)
    params = {**_ANY, "exact_numbers": False, "p_label_last": 1.0, "gen_weight": 0.0}
    net = TabularGPT([3], [1], 1, **params, label_bins=bins)
    x = torch.ones(300, 1, dtype=torch.int64)
    loss, target = net(torch.empty(300, 0), x, torch.tensor(y)[:, None]), []
    p = net.label_log_posterior(x[:1]).exp()[0].detach()
    for row in range(0, 300, 5):  # the slope of a cross-entropy is prediction - target
        slope, = torch.autograd.grad(loss[row], net.label_head.bias, retain_graph=True)
        target.append((p - slope).numpy())
    target = np.array(target)
    assert target.min() > -1e-5 and ((target > 1e-4).sum(1) <= 2).all()
    np.testing.assert_allclose(target @ bins[1], y[::5], atol=1e-4)


def test_the_first_prediction_is_the_mean_of_the_label():
    y = np.random.default_rng(0).lognormal(0, 1.5, 1000)
    X = pd.DataFrame({"a": np.resize(["x", "y"], 1000)})
    model = MasaRegressor(**{**_KW, "n_epochs": 0}).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y.mean(), atol=0.1 * y.std())


def test_init_model_reaches_new_labels():
    X, _ = _table(400)
    y = np.random.default_rng(1).random(400)
    first = MasaRegressor(**{**_KW, "n_epochs": 2}).fit(X, y)
    before = first.resolved_model_params_["label_bins"]
    for shift, moved in ((5.0, -1), (-5.0, 0)):
        new, w = y + shift, np.ones(400)
        new[0], w[0] = 100 * shift, 0.0  # no weight, not looked at
        model = MasaRegressor(**{**_KW, "n_epochs": 6}).fit(X, new, w, init_model=first)
        np.testing.assert_allclose(model.predict(X), 0.5 + shift, atol=0.6)
        edges, points = model.resolved_model_params_["label_bins"]
        scaled = (new[1:] - first.target_mean_) / first.target_std_
        assert points[moved] == pytest.approx([scaled.min(), 0, scaled.max()][moved], rel=1e-5)
        points[moved] = before[1][moved]
        assert [edges, points] == before  # all else belongs to the network


def test_init_model_that_knows_one_label():
    X, _ = _table(60)
    first = MasaRegressor(**{**_KW, "n_epochs": 1}).fit(X, np.full(60, 2.5))
    again = MasaRegressor(**{**_KW, "n_epochs": 1}).fit(X, np.full(60, 2.5), init_model=first)
    np.testing.assert_allclose(again.predict(X), 2.5)
    with pytest.raises(ValueError, match="init_model.*one value"):
        MasaRegressor(**_KW).fit(X, np.arange(60.0), init_model=first)


def test_one_value_of_the_label():
    X, _ = _table(60)
    model = MasaRegressor(**{**_KW, "n_epochs": 1}).fit(X, np.full(60, 2.5))
    np.testing.assert_allclose(model.predict(X), 2.5)


def test_predicts_on_the_scale_of_the_label(tmp_path):
    (X, y), (test, truth) = _table(), _table(400, 1)
    model = MasaRegressor(**_KW, n_ens=2, restore_best=True).fit(X, y, eval_set=[(test, truth)])
    p = model.predict(test)
    assert p.shape == (400,)
    assert np.sqrt(np.mean((p - truth) ** 2)) < 0.35 * truth.std()
    assert model.best_score_ < 0.4 * truth.std()
    np.testing.assert_allclose(model.predict_members(test).mean(1), p, rtol=1e-5)
    model.save_model(str(tmp_path / "m"))
    loaded = MasaRegressor.load_model(str(tmp_path / "m"))
    np.testing.assert_allclose(loaded.predict(test), p, rtol=1e-6)
    # Other rows, but the bins belong to the network.
    still = MasaRegressor(**{**_KW, "n_epochs": 0}, n_ens=2)
    still.fit(X[:300], y[:300], init_model=loaded)
    np.testing.assert_allclose(still.predict(test), p, rtol=1e-6)
    with pytest.raises(ValueError, match="needs a MasaClassifier .* got a MasaRegressor"):
        sample(model, 3)


def test_the_prediction_is_the_weighted_mean():
    """Where the columns say nothing: labels 0 and 10, the latter with three times the weight."""
    X = pd.DataFrame({"a": np.resize(["x", "y"], 600)})
    y = np.resize([0.0, 0.0, 10.0, 10.0], 600)
    w = np.where(y > 0, 3.0, 1.0)
    y[:60], w[:60] = 1e6, 0.0  # left out
    for standardize in (True, False):
        model = MasaRegressor(**{**_KW, "n_epochs": 3}, target_standardize=standardize)
        np.testing.assert_allclose(model.fit(X, y, sample_weight=w).predict(X), 7.5, atol=0.5)


def test_bf16_prediction_keeps_the_digits_of_the_label():
    X, y = _table(600)
    year = np.round(2005 + 15 * np.tanh((y - y.mean()) / y.std()))
    model = MasaRegressor(**{**_KW, "n_epochs": 2}, target_standardize=False).fit(X, year)
    p = model.predict(X)
    half = model.set_params(amp_predict=True).predict(X)
    assert len(np.unique(half)) > 100
    np.testing.assert_allclose(half, p, atol=0.5)


@pytest.mark.parametrize("change,match", [
    ({"model_params": {**_ANY, "label_position": "first"}}, "label_position"),
    ({"model_params": {**_ANY, "read": "both"}}, "read"),
    ({"objective": "mae"}, "objective"),
])
def test_what_a_numeric_label_needs(change, match):
    X, y = _table(60)
    with pytest.raises(ValueError, match=match):
        MasaRegressor(**{**_KW, **change}).fit(X, y)


def test_one_label_only():
    X, y = _table(60)
    with pytest.raises(ValueError, match="one target"):
        MasaRegressor(**_KW).fit(X, np.stack([y, y], 1))


def test_the_prediction_is_the_mean_over_the_orders():
    """Not the mean of a product of their distributions, which leans to the sharper one."""
    torch.manual_seed(0)
    net = TabularGPT([3, 3], [1, 1], 1, d_model=8, n_layers=1, n_heads=1, n_orders=2,
                     label_position="any", label_bins=[[1.0, 5.0], [0.0, 2.0, 10.0]])  # fmt: skip
    net.eval()
    torch.nn.init.normal_(net.label_head.weight, std=2.0)
    x, none = torch.tensor([[1, 2], [2, 1], [3, 3]]), torch.empty(3, 0)
    orders, by_order = net._orders(), []
    for order in orders:
        net._orders = lambda order=order: order[None]
        by_order.append(net(none, x))
    net._orders = lambda: orders
    assert (by_order[0] - by_order[1]).abs().max() > 0.1
    torch.testing.assert_close(net(none, x), torch.stack(by_order).mean(0))
    # A point that no order can give leaves the gradient of the prediction finite.
    net.label_head.bias.data[:2] = torch.tensor([200.0, 0.0])
    net(none, x).sum().backward()
    assert net.label_head.bias.grad.isfinite().all()
