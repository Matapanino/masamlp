"""``model="gnn"``: copies of rows, rows without weight and missing categories."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
from masamlp.models import gnn

SMALL = {"model": "gnn", "n_epochs": 1, "batch_size": 256, "device": "cpu", "random_state": 0,
         "model_params": {"neighbor_heads": 0, "trunk_params": {"hidden_sizes": [16]}}}  # fmt: skip
IDENTITY = {"transform_name": "identity", "robust": False, "pair_keys": False}
SIGMOID = {**IDENTITY, "transform_name": "sigmoid", "n_label_classes": 2}


def search(x_num, x_cat, y, params, weight=None):
    n = len(y)
    x_num = torch.empty(n, 0) if x_num is None else torch.tensor(x_num).float()
    x_cat = torch.empty(n, 0).long() if x_cat is None else torch.as_tensor(x_cat).long()
    return gnn.find_keys(x_num, x_cat, torch.as_tensor(y), weight, params)


def oversampled(seed=0):
    """One positive in twenty, each held 19 times; the target follows nothing."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=1000)})
    X["id"] = [f"v{i}" for i in rng.integers(40, size=1000)]
    y = np.repeat([0, 1], [950, 50])
    rows = np.concatenate([np.arange(950), np.repeat(np.arange(950, 1000), 19)])
    return X.iloc[rows].reset_index(drop=True), y[rows]


def test_the_counts_do_not_say_how_often_a_row_was_copied(monkeypatch):
    """In a table with a copied minority that number is the target."""
    monkeypatch.setattr(gnn, "choose_keys", lambda *args: [((1,), 0.01)])
    X, y = oversampled()
    model = MasaClassifier(**SMALL).fit(X, y)
    model.predict_proba(X)
    net = model.models_[0]
    assert net.copies
    counts = net._corpus_inputs(torch.arange(len(y)))[0][:, -1].numpy()
    assert pd.Series(counts).groupby(X["id"]).nunique().max() == 1
    distinct = X.drop_duplicates()["id"].value_counts()
    np.testing.assert_allclose(np.expm1(counts / 0.2), X["id"].map(distinct) - 1, atol=1e-3)


def test_one_contradiction_does_not_hide_the_copies():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(10_000, 3)), np.zeros(10_000)
    y[:100] = 1
    x[0] = x[200]
    assert search(np.tile(x, (2, 1)), None, np.tile(y, 2), SIGMOID) == {
        "keys": [], "shrinkage": pytest.approx(10 * 0.01 * 0.99, rel=0.02), "copies": True,
    }  # fmt: skip


def test_rows_without_any_value_do_not_hide_the_copies():
    rng = np.random.default_rng(0)
    x, y = np.tile(rng.normal(size=(1000, 3)), (2, 1)), np.tile(rng.normal(size=1000), 2)
    x, y = np.vstack([x, np.zeros((6, 3))]), np.concatenate([y, rng.normal(size=6)])
    assert search(x, None, y, IDENTITY)["copies"]


def test_rows_of_one_level_with_little_noise_are_no_copies():
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(1, 41), 15)[:, None]
    y = rng.normal(size=41)[ids[:, 0]] + 0.05 * rng.normal(size=600)
    found = search(None, ids, y, IDENTITY)
    assert not found["copies"] and [k for k, _ in found["keys"]] == [[0]]
    # Another output on a much larger scale decides nothing.
    both = np.column_stack([y, 1000.0 * ids[:, 0]])
    assert not search(None, ids, both, IDENTITY)["copies"]


def test_rare_targets_that_agree_by_chance_are_no_copies():
    rng = np.random.default_rng(0)
    ids = rng.integers(1, 1000, size=(4000, 1))
    assert not search(None, ids, rng.random(4000) < 0.02, SIGMOID)["copies"]


def test_a_copied_minority_does_not_make_noise_a_key():
    X, y = oversampled()
    noise = np.random.default_rng(1).integers(1, 41, size=1000)
    rows = X.groupby(["a", "id"], sort=False).ngroup().to_numpy()
    found = search(X[["a"]].to_numpy(), noise[rows][:, None], y, SIGMOID)
    assert found["copies"] and not found["keys"]


def test_a_missing_category_is_no_evidence_for_its_column():
    """Rows without a category are not connected; they may differ from the rest."""
    rng = np.random.default_rng(0)
    ids = rng.integers(1, 21, size=2000)
    ids[rng.random(2000) < 0.4] = 0
    y = 3.0 * (ids == 0) + rng.normal(size=2000)
    x = rng.normal(size=(2000, 1))
    assert not search(x, ids[:, None], y, IDENTITY)["keys"]
    pairs = {**IDENTITY, "pair_keys": True}
    other = rng.integers(1, 7, size=2000)
    columns = np.column_stack([ids, other])
    assert not search(x, columns, y + 1.0 * (other == 2), pairs)["keys"]
    level = rng.normal(size=21)[ids] * (ids > 0)
    assert [k for k, _ in search(x, ids[:, None], y + level, IDENTITY)["keys"]] == [[1]]


def test_the_target_of_a_row_without_weight_does_not_limit_the_others():
    """A robust loss limits residuals by their median, of rows that count."""
    X = pd.DataFrame({"id": [f"v{i}" for i in np.random.default_rng(0).integers(30, size=600)]})
    X["a"] = np.random.default_rng(1).normal(size=600)
    y = X["id"].str[1:].astype(float).to_numpy() / 10 + np.random.default_rng(2).normal(size=600)
    weight = (np.arange(600) % 5 > 2).astype(float)
    settings = {**SMALL, "objective": "mae", "target_standardize": False}

    def tables(target):
        model = MasaRegressor(**settings).fit(X, target, sample_weight=weight)
        model.predict(X)
        net = model.models_[0]
        net.invalidate_eval_cache()
        return net._tables()

    usual, wild = tables(y), tables(np.where(weight > 0, y, 1e6 + np.arange(600)))
    assert usual["r"].abs().max() > 0.1
    torch.testing.assert_close(wild["r"], usual["r"])
    torch.testing.assert_close(wild["total_r"], usual["total_r"])


def test_rows_of_flags_get_numbers_of_their_own():
    """A sum of products numbers two rows in 2**33 alike when all columns are -1 or 1."""
    flags = torch.randint(2, (300_000, 40), generator=torch.Generator().manual_seed(0))
    distinct = len((flags * 2 ** torch.arange(40)).sum(1).unique())
    found = gnn._number_equal_rows(flags * 2.0 - 1.0, torch.empty(300_000, 0).long())
    assert int(found.max()) + 1 == distinct


def test_a_start_from_a_fitted_model_does_not_search_for_keys(monkeypatch):
    X, y = oversampled()
    first = MasaClassifier(**SMALL).fit(X, y)
    monkeypatch.setattr(gnn, "choose_keys", lambda *args: pytest.fail("searched"))
    assert MasaClassifier(**SMALL).fit(X, y, init_model=first).models_[0].copies
