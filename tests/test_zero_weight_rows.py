"""The label of a row with ``sample_weight`` zero is not read, whatever stands in its place."""

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
from masamlp import sklearn as estimators
from masamlp.core import ensemble, trainer
from masamlp.core.objectives import make_objective
from masamlp.core.schedules import flat_cos

KW = dict(n_epochs=2, device="cpu", random_state=0)


def table(n=240):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    X["d"] = [f"v{i}" for i in rng.integers(0, 12, n)]
    weight = rng.random(n) + 0.5
    weight[::4] = 0.0
    return X, 3 * X["a"].to_numpy() + 50, weight


@pytest.mark.parametrize("placeholder", [-999.0, 1e30])
@pytest.mark.parametrize("model", ["realmlp", "resnet", "tabm", "cnn", "gnn", "tabr", "modernnca"])
def test_regression(model, placeholder):
    X, y, weight = table()
    a = MasaRegressor(model=model, **KW).fit(X, y, sample_weight=weight)
    b = MasaRegressor(model=model, **KW).fit(
        X, np.where(weight == 0, placeholder, y), sample_weight=weight
    )
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    assert abs(a.predict(X).mean() - 50) < 10


@pytest.mark.parametrize("params", [
    {"objective": "mae"}, {"objective": "quantile"}, {"clip_predictions": True},
    {"n_ens": 2, "ens_mode": "vectorized"}, {"objective": "poisson"},
])  # fmt: skip
def test_regression_settings(params):
    X, y, weight = table()
    out = [
        MasaRegressor(model="realmlp", **KW, **params).fit(X, t, sample_weight=weight).predict(X)
        for t in (y, np.where(weight == 0, 900.0, y))
    ]
    np.testing.assert_array_equal(*out)


@pytest.mark.parametrize("placeholder", [-1.0, 1e30])
@pytest.mark.parametrize("params", [
    {"objective": "poisson"}, {"target_standardize": False},
    {"target_standardize": False, "clip_predictions": True},
    {"objective": make_objective(lambda t, raw: (raw[:, 0] - t).abs(), transform="exp",
                                 target_dtype="int64")},
    {"model": "tabr", "target_standardize": False}, {"model": "cnn", "objective": "poisson"},
])  # fmt: skip
def test_targets_that_are_not_standardized(params, placeholder):
    X, y, weight = table()
    y = y.round()
    out = [
        MasaRegressor(**KW, **params).fit(X, t, sample_weight=weight).predict(X)
        for t in (y, np.where(weight == 0, placeholder, y))
    ]
    np.testing.assert_array_equal(*out)


@pytest.mark.parametrize("model", ["resnet", "cnn"])
def test_soft_labels(model):
    X, y, weight = table()
    y = np.where(y > 50, 0.9, 0.2)
    out = [
        MasaClassifier(model=model, **KW).fit(X, t, sample_weight=weight).predict_proba(X)
        for t in (y, np.where(weight == 0, -999.0, y))
    ]
    np.testing.assert_array_equal(*out)


@pytest.mark.parametrize("params", [{}, {"target_standardize": False}])
def test_several_targets(params):
    X, y, weight = table()
    Y = np.stack([y, -y], 1)
    hidden = np.where(weight[:, None] == 0, 1e30, Y)
    out = [
        MasaRegressor(**KW, **params).fit(X, t, sample_weight=weight).predict(X)
        for t in (Y, hidden)
    ]
    np.testing.assert_array_equal(*out)


def test_rows_with_any_weight_still_set_the_scale_alike():
    X, y, weight = table()
    model = MasaRegressor(**KW).fit(X, y, sample_weight=weight + 0.1)
    assert model.target_mean_[0] == y.mean()
    assert model.target_std_[0] == y.std()
    given = y.copy()
    for standardize in (True, False):
        MasaRegressor(target_standardize=standardize, **KW).fit(X, y, sample_weight=weight)
    np.testing.assert_array_equal(y, given)  # the caller's array is left alone


def test_balanced_classes_are_counted_on_the_rows_that_count():
    X, y, weight = table()
    y = (y > 50).astype(int)
    kw = dict(class_weight="balanced", **KW)
    a = MasaClassifier(**kw).fit(X, y, sample_weight=weight)
    b = MasaClassifier(**kw).fit(X, np.where(weight == 0, 1, y), sample_weight=weight)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("ens", [{}, {"n_ens": 2, "ens_mode": "vectorized"}])
def test_schedules_do_not_wait_for_a_batch_without_weight(monkeypatch, ens):
    X, y, _ = table(32)
    weight = np.linspace(1, 2, 32)
    weight[24:] = 0  # the last of four batches
    for module in (trainer, ensemble):
        monkeypatch.setattr(
            module, "_make_epoch_batches", lambda **_: list(torch.arange(32).split(8))
        )
    rates, step = [], torch.optim.AdamW.step

    def record(optimizer, *args, **kwargs):
        rates.append(optimizer.param_groups[-1]["lr"] / optimizer.param_groups[-1]["lr_factor"])
        return step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", record)
    MasaRegressor(model="realmlp", batch_size=8, learning_rate=0.01, lr_scheduler="flat_cos",
                  **KW, **ens).fit(X, y, sample_weight=weight)
    assert rates == pytest.approx([0.01 * flat_cos(t / 8) for t in (0, 1, 2, 4, 5, 6)])


@pytest.mark.parametrize("limit", [65536, 100])
@pytest.mark.parametrize("model", ["realmlp", "realm", "auxiliary_ordinal", "cnn", "gnn"])
def test_the_data_driven_start_reads_only_the_rows_that_count(monkeypatch, model, limit):
    monkeypatch.setattr(estimators, "DATA_INIT_ROWS", limit)
    start = {"init_mode": "std+he5", "zero_init_output": False}
    params = {
        "cnn": {"trunk_params": start}, "gnn": {"trunk_params": start},
        "auxiliary_ordinal": dict(
            parent_num_idx=[0], parent_cat_idx=[], excluded_num_idx=[1, 2], excluded_cat_idx=[0],
            auxiliary_target_cat_idx=0, auxiliary_class_order=list(range(1, 13)),
            backbone_params=start),
    }.get(model, start)  # fmt: skip
    X, y, weight = table()
    networks = []
    for placeholder in (0.0, 1000.0):
        given = X.copy()
        given.loc[weight == 0, list("abc")] = placeholder
        est = MasaClassifier(model=model, model_params=params, numeric_scaler="none",
                             cat_encoding="embedding", learning_rate=0.0, **KW)
        networks.append(est.fit(given, y > 50, sample_weight=weight).model_)
    for (name, a), b in zip(networks[0].named_parameters(), networks[1].parameters(), strict=True):
        assert torch.equal(a, b), name


def test_the_data_driven_start_is_that_of_the_table_without_them():
    X, y, weight = table()
    kept = weight > 0
    kw = dict(model_params={"init_mode": "std+he5"}, numeric_scaler="none", learning_rate=0.0,
              cat_encoding="embedding", categorical_features=["d"], model="realmlp", **KW)
    a = MasaRegressor(**kw).fit(X, y, sample_weight=weight).model_
    b = MasaRegressor(**kw).fit(X[kept], y[kept], sample_weight=weight[kept]).model_
    assert torch.equal(a.trunk[0].weight, b.trunk[0].weight)
    assert torch.equal(a.trunk[0].bias, b.trunk[0].bias)
