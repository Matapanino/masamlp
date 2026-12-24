"""``model="gnn"``: which values connect rows, and what of that a fitted model keeps."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from masamlp import MasaClassifier, MasaRegressor, make_objective
from masamlp.models import gnn

SMALL = {"model": "gnn", "n_epochs": 1, "batch_size": 64, "device": "cpu", "random_state": 0}


def interaction(n, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    return X, 2.0 * np.sign(X["a"] * X["b"]) + 0.1 * rng.normal(size=n)


@pytest.mark.parametrize("smaller", ["init_model", "candidate_budget"])
def test_a_pair_keeps_its_intervals_with_fewer_rows(smaller):
    """With 200 rows the exact values of two continuous columns would connect nothing."""
    X, y = interaction(3000)
    wanted = {"key_columns": {"force": [["a", "b"]]}, "neighbor_heads": 0, "n_keys": 1}
    model = MasaRegressor(**SMALL, model_params=wanted)
    first = model.fit(X, y).model_
    if smaller == "init_model":
        few = X.iloc[:200], y.iloc[:200]
        second = MasaRegressor(**SMALL, model_params=wanted).fit(*few, init_model=model).model_
    else:
        budget = MasaRegressor(**SMALL, model_params=wanted, candidate_budget=200)
        second = budget.fit(X, y).model_
    for net in (first, second):
        net._read_corpus()
    a, b = (first.keys[0], second.keys[0])
    assert a.binned == b.binned == [True, True]
    for side in ("levels_0", "levels_1"):
        torch.testing.assert_close(getattr(a, side), getattr(b, side), rtol=0, atol=0)
    assert float((second.node_counts[:-1] > 1).float().mean()) > 0.2


def test_weights_count_in_the_choice_of_the_keys():
    rng = torch.Generator().manual_seed(0)
    x_cat = torch.randint(1, 60, (3000, 2), generator=rng)
    level = torch.randn(60, generator=rng)
    y = level[x_cat[:, 0]] + torch.randn(3000, generator=rng)
    weight = torch.ones(3000)
    weight[2000:] = 1e-9
    y[2000:] += 50.0 * level[x_cat[2000:, 1]]  # says that the other column matters
    x_num, params = torch.empty(3000, 0), {"transform_name": "identity", "robust": False}
    part = gnn.find_keys(x_num[:2000], x_cat[:2000], y[:2000], None, params)
    faint = gnn.find_keys(x_num, x_cat, y, weight, params)
    assert [k[0] for k in part["keys"]] == [k[0] for k in faint["keys"]] == [[0]]
    assert faint["keys"][0][1] == pytest.approx(part["keys"][0][1], rel=1e-4)
    assert gnn.find_keys(x_num, x_cat, y, 7 * weight, params) == faint


def test_the_shrinkage_starts_at_the_weighted_rate_of_a_class():
    rng = torch.Generator().manual_seed(0)
    y = (torch.arange(10_000) % 100 == 0).long()
    weight = torch.where(y == 1, 50.0, 1 / 1.98)
    params = {"transform_name": "sigmoid", "robust": False}
    x_cat = torch.randint(1, 60, (10_000, 1), generator=rng)
    found = gnn.find_keys(torch.empty(10_000, 0), x_cat, y, weight, params)
    assert found["shrinkage"] == pytest.approx(10 * 0.25, rel=1e-3)


def test_a_sample_of_a_large_table_does_not_hide_that_a_number_repeats(monkeypatch):
    monkeypatch.setattr(gnn, "_SELECTION_ROWS", 4000)
    ids = torch.arange(20_000.0).repeat(2)[:, None]
    r = torch.randn(20_000, generator=torch.Generator().manual_seed(0)).repeat(2)[:, None]
    x_cat = torch.empty(40_000, 0, dtype=torch.int64)
    assert [key for key, _ in gnn.choose_keys(ids, x_cat, r, 16, False)] == [(0,)]
    alone = torch.arange(40_000.0)[:, None]
    assert not gnn.choose_keys(alone, x_cat, r, 16, False)


def test_a_forbidden_column_takes_its_missing_indicator_along():
    names = ["week", "store", "week (missing)"]
    assert gnn._requested_keys({"forbid": ["week"]}, names)[1] == {0, 2}
    assert gnn._requested_keys({"forbid": ["week (missing)"]}, names)[1] == {2}


@pytest.mark.parametrize("classes", [2, 10])
def test_the_error_of_the_evidence_is_right_with_many_outputs(classes):
    """The columns of a one-hot target depend on each other."""
    rng = torch.Generator().manual_seed(0)
    evidence = []
    for _ in range(300):
        y = F.one_hot(torch.randint(classes, (600,), generator=rng), classes).double()
        r, w = y - y.mean(0), torch.ones(600, dtype=torch.float64)
        codes = torch.randint(100, (600,), generator=rng)
        tau2, error, _ = gnn._group_statistics(codes, 100, r, w, spread=gnn._spread(r, w))
        evidence.append(tau2 / error)
    assert np.std(evidence) == pytest.approx(1.0, abs=0.15)


def test_a_custom_loss_with_a_column_of_labels():
    rng = np.random.default_rng(0)
    ids = rng.choice(list("abcdefghijklmnopqrst"), 300)
    X = pd.DataFrame({"a": rng.normal(size=300), "id": ids})
    y = (X["id"].map(ord).to_numpy() + rng.integers(2, size=300)) % 3
    loss = make_objective(
        lambda y, z: F.cross_entropy(z, y.reshape(-1).long(), reduction="none"),
        transform="softmax", out_dim=3,
    )  # fmt: skip
    p = MasaClassifier(**SMALL, objective=loss).fit(X, y).predict_proba(X)
    assert p.shape == (300, 3) and np.isfinite(p).all()


def test_the_start_does_not_depend_on_the_last_digits():
    """A sum over many rows rounds differently with other threads, and a checkpoint
    compares what was found."""
    X, y = interaction(500)
    found = gnn.find_keys(
        torch.from_numpy(X.to_numpy(np.float32)), torch.empty(500, 0, dtype=torch.int64),
        torch.from_numpy(y.to_numpy(np.float32)), None,
        {"transform_name": "identity", "robust": False, "key_columns": {"force": ["0"]}},
    )  # fmt: skip
    for value in (found["shrinkage"], *(key[1] for key in found["keys"])):
        assert value == float(f"{value:.6g}") and math.isfinite(value)


def test_a_failure_while_the_tables_are_built_leaves_the_trunk_training(monkeypatch):
    X, y = interaction(300)
    net = MasaRegressor(**SMALL).fit(X, y).model_.train()
    net.invalidate_eval_cache()

    def fail(*_):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(net.trunk, "forward", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        net._tables()
    assert net.trunk.training


def test_a_lone_column_of_noise_connects_nothing():
    rng = torch.Generator().manual_seed(0)
    found = 0
    for _ in range(200):
        ids = torch.randint(1, 80, (800, 1), generator=rng)
        r = torch.randn(800, 1, generator=rng)
        found += len(gnn.choose_keys(torch.empty(800, 0), ids, r, 16, True))
    assert found < 12  # with a bar of one standard error it would be 32


def test_the_error_of_the_evidence_is_right_when_classes_have_weights():
    """Ten classes, one of them rare and weighted up."""
    rng = torch.Generator().manual_seed(0)
    p = torch.tensor([0.02, *[0.98 / 9] * 9])
    evidence = []
    for _ in range(300):
        label = torch.multinomial(p, 2000, True, generator=rng)
        w = (1 / (10 * p))[label].double()
        r = gnn._center(F.one_hot(label, 10).double(), w)
        codes = torch.randint(60, (2000,), generator=rng)
        tau2, error, _ = gnn._group_statistics(codes, 60, r, w, spread=gnn._spread(r, w))
        evidence.append(tau2 / error)
    assert np.std(evidence) == pytest.approx(1.0, abs=0.15)


def test_the_order_of_copies_with_other_weights_does_not_matter():
    rng = torch.Generator().manual_seed(0)
    x_cat = torch.stack([torch.randint(1, 30, (600,), generator=rng), torch.arange(1, 601)], 1)
    level = torch.randn(30, generator=rng)
    y = level[x_cat[:, 0]] + torch.randn(600, generator=rng)
    light = torch.where(torch.arange(600) % 2 == 0, 0.01, 0.5)
    found = [
        gnn.find_keys(
            torch.empty(1200, 0), x_cat.repeat(2, 1), y.repeat(2), torch.cat(weights),
            {"transform_name": "identity", "robust": False},
        )
        for weights in ([light, torch.ones(600)], [torch.ones(600), light])
    ]  # fmt: skip
    assert found[0]["copies"] and found[0] == found[1]


def test_the_search_reads_the_intervals_that_the_network_gets(monkeypatch):
    """In a sample the rare values of a number are missing, and few enough are left to
    keep them apart; the network sees them all and cuts the number into intervals."""
    monkeypatch.setattr(gnn, "_SELECTION_ROWS", 4000)
    rng = torch.Generator().manual_seed(0)
    a = torch.randint(250, (40_000,), generator=rng).float()
    a[:10] = 1000.0 + torch.arange(10)
    b = torch.randint(1, 41, (40_000,), generator=rng)
    u = 3.0 * torch.randn(250, 41, generator=rng)
    y = u[a.clamp(max=249).long(), b] + torch.randn(40_000, generator=rng)
    params = {"transform_name": "identity", "robust": False}
    found = gnn.find_keys(a[:, None], b[:, None], y, None, params)["keys"]
    # The groups of 16 intervals hold many levels of a each, and these cancel.
    assert [0, 1] not in [columns for columns, *_ in found]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a second kind of device")
@pytest.mark.parametrize("model", ["gnn", "tabr", "modernnca"])
def test_the_numbers_of_the_rows_follow_the_model_to_its_device(model):
    X, y = interaction(300)
    fitted = MasaRegressor(**{**SMALL, "model": model, "device": "mps"}).fit(X, y)
    averages, _ = fitted._member_averages(X, rows=torch.arange(300))
    assert np.isfinite(averages[0]).all()
