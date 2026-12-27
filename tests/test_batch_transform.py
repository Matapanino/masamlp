"""``batch_transform``: a function that changes each training batch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.base import clone

from masamlp import MasaClassifier, MasaRegressor
from masamlp.data.dataset import TabularData

RNG = np.random.default_rng(0)
X = pd.DataFrame(RNG.normal(size=(240, 4)), columns=list("abcd"))
X["c"] = pd.Categorical(RNG.integers(0, 3, 240))
Y = (X["a"] + RNG.normal(size=240) > 0).astype(int).to_numpy()
SETTINGS = {"model": "realmlp", "n_epochs": 3, "device": "cpu", "random_state": 0, "batch_size": 64}


def unchanged(batch):
    return batch


def noise(batch):
    return replace(batch, x_num=batch.x_num + 0.1 * torch.randn_like(batch.x_num))


def mixup(batch):
    """Mix pairs of rows; each result counts for both labels."""
    other = torch.randperm(len(batch))
    x_num = 0.7 * batch.x_num + 0.3 * batch.x_num[other]
    weight = torch.ones_like(x_num[..., 0]) if batch.weight is None else batch.weight
    return replace(
        batch,
        x_num=torch.cat([x_num, x_num]),
        x_cat=torch.cat([batch.x_cat, batch.x_cat]),
        y=torch.cat([batch.y, batch.y[other]]),
        weight=torch.cat([0.7 * weight, 0.3 * weight[other]]),
    )


def zero_in_place(batch):
    batch.x_num.zero_()
    return batch


def zero_a_copy(batch):
    return replace(batch, x_num=torch.zeros_like(batch.x_num))


def predict(transform, **settings):
    return (
        MasaClassifier(batch_transform=transform, **{**SETTINGS, **settings})
        .fit(X, Y)
        .predict_proba(X)
    )


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
@pytest.mark.parametrize("batch_size", [64, None])
def test_an_unchanged_batch_gives_the_same_model(ens_mode, batch_size):
    settings = {"n_ens": 2, "ens_mode": ens_mode, "batch_size": batch_size}
    np.testing.assert_array_equal(predict(unchanged, **settings), predict(None, **settings))


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"batch_size": None},
        {"n_ens": 2, "ens_mode": "vectorized"},
        {"class_weight": "balanced"},
        {"model": "tabm", "model_params": {"k": 4}, "share_training_batches": False},
        {"model": "resnet", "cat_encoding": "onehot"},
    ],
    ids=["loop", "full_batch", "vectorized", "class_weight", "member_batches", "onehot"],
)
def test_mixup_can_add_rows_and_weights(settings):
    mixed = predict(mixup, **settings)
    assert np.isfinite(mixed).all()
    assert np.abs(mixed - predict(None, **settings)).max() > 1e-4
    np.testing.assert_array_equal(mixed, predict(mixup, **settings))


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
@pytest.mark.parametrize("batch_size", [64, None])
def test_editing_the_batch_in_place_leaves_the_training_rows_alone(ens_mode, batch_size):
    seen = []

    def look_then_zero(batch):
        seen.append(float(batch.x_num.abs().sum()))
        return zero_in_place(batch)

    settings = {"n_ens": 2, "ens_mode": ens_mode, "batch_size": batch_size}
    np.testing.assert_array_equal(
        predict(look_then_zero, **settings), predict(zero_a_copy, **settings)
    )
    assert min(seen) > 0


def test_every_scheduled_step_sees_the_scaled_inputs_and_the_target():
    seen = []

    def look(batch):
        seen.append((batch.x_num.shape, batch.x_cat.shape, float(batch.y.std())))
        return batch

    model = MasaRegressor(batch_transform=look, **SETTINGS).fit(X, 1000 * X["a"] + 5)
    assert [s[0] for s in seen[:4]] == [(64, 3), (64, 3), (64, 3), (48, 3)]
    assert {s[1][1] for s in seen} == {1}
    assert all(0.5 < s[2] < 1.5 for s in seen)  # standardized
    model.predict(X)
    assert len(seen) == 3 * 4  # training only


@pytest.mark.parametrize("model", ["tabr", "modernnca"])
def test_retrieval_models_need_the_same_rows(model):
    assert np.isfinite(predict(noise, model=model)).all()
    with pytest.raises(ValueError, match="number of rows"):
        predict(mixup, model=model)


def test_the_return_value_is_checked():
    with pytest.raises(TypeError, match="batch_transform must return"):
        predict(lambda batch: None)
    with pytest.raises(TypeError, match="batch_transform must be"):
        predict("mixup")


@pytest.mark.parametrize("ens_mode", ["loop", "vectorized"])
def test_a_random_transform_resumes_exactly(tmp_path, ens_mode):
    settings = {**SETTINGS, "n_ens": 2, "ens_mode": ens_mode, "batch_transform": noise}

    def stop(info):
        if info.epoch == 0:
            info.stop()

    whole = MasaClassifier(**settings).fit(X, Y).predict_proba(X)
    MasaClassifier(**settings).fit(X, Y, checkpoint_dir=tmp_path, callbacks=[stop])
    resumed = MasaClassifier(**settings).fit(X, Y, checkpoint_dir=tmp_path)
    np.testing.assert_array_equal(resumed.predict_proba(X), whole)
    with pytest.raises(ValueError, match="another fit"):
        MasaClassifier(**{**settings, "batch_transform": mixup}).fit(
            X, Y, checkpoint_dir=tmp_path
        )


def test_clone_keeps_it_and_a_saved_model_asks_for_it(tmp_path):
    model = MasaClassifier(batch_transform=noise, restore_best=True, **SETTINGS)
    assert clone(model).batch_transform is noise
    model.fit(X, Y, eval_set=[(X, Y)])
    with pytest.warns(UserWarning, match="batch_transform"):
        model.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
    with pytest.raises(ValueError, match="batch_transform"):
        loaded.refit(X, Y)
    loaded.set_params(batch_transform=noise).refit(X, Y)


def test_the_documented_mixup_leaves_the_shared_generator_alone():
    """Members on several GPUs train at the same time: each seeds its own device only."""
    text = (Path(__file__).parents[1] / "docs" / "parameters.md").read_text(encoding="utf-8")
    code = next(c for c in text.split("```python\n") if "def mixup(" in c)
    code = code.split("MasaClassifier(")[0]
    space = {}
    exec(code, space)
    batch = TabularData(*(torch.zeros(6, 2, dtype=t, device="meta") for t in (None, torch.int64)),
                        y=torch.zeros(6, device="meta"))
    before = torch.get_rng_state()
    assert len(space["mixup"](batch)) == 12
    assert torch.equal(torch.get_rng_state(), before)
