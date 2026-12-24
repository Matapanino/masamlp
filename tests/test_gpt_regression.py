"""MasaRegressor(model="gpt"): a numeric label is read as a quantile bin."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaRegressor
from masamlp.generative import sample
from masamlp.models.gpt import find_label_bins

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
    edges, means = _bins(y)
    assert len(means) == 64 == len(edges) + 1
    code = np.searchsorted(np.float32(edges), y, side="right")
    assert np.bincount(code).min() >= 5000 // 64 - 1
    np.testing.assert_allclose(means, pd.Series(y).groupby(code).mean(), atol=1e-6)
    assert len(_bins(y[:900])[1]) == 30  # a small table supports fewer
    # Weighted means; rows without weight are not looked at.
    edges, means = _bins([0, 0, 1, 1, 99], [1, 1, 1, 3, 0])
    assert (edges, means) == ([1.0], [0.0, 1.0])
    edges, means = _bins(np.r_[np.zeros(500), 4, 6], np.r_[np.ones(500), 1, 3])
    assert (edges, means) == ([4.0], [0.0, 5.5])  # the zeros keep a bin to themselves
    assert _bins(np.full(10, 2.5)) == [[], [2.5]]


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
    still = MasaRegressor(**{**_KW, "n_epochs": 0}, n_ens=2).fit(test, truth, init_model=loaded)
    np.testing.assert_allclose(still.predict(test), p, rtol=1e-6)
    with pytest.raises(ValueError, match="classifier"):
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
