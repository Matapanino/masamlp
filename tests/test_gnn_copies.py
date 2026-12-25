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


def measured_twice(n_copied, n_repeated, seed=0):
    """Every input twice: ``n_copied`` rows with their target, and ``n_repeated``
    inputs with two measurements of their own."""
    rng = np.random.default_rng(seed)
    x, copied = rng.normal(size=(n_copied + n_repeated, 3)), rng.normal(size=n_copied)
    y = [np.concatenate([copied, rng.normal(size=n_repeated)]) for _ in range(2)]
    return np.tile(x, (2, 1)), np.concatenate(y)


@pytest.mark.parametrize(("n_copied", "copies"), [(1000, True), (200, True), (0, False)])
def test_copies_are_found_among_repeated_measurements(n_copied, copies):
    x, y = measured_twice(n_copied, 1000)
    assert search(x, None, y, IDENTITY)["copies"] == copies
    assert search(x, None, np.column_stack([y, -y]), IDENTITY)["copies"] == copies


@pytest.mark.parametrize("zeros", [False, True])
def test_the_target_of_a_copied_row_does_not_reach_its_message(zeros):
    """Nothing explains these targets, so nothing may agree with them."""
    x, y = measured_twice(300, 300)
    if zeros:
        y = np.where(np.tile(np.random.default_rng(1).random(600) < 0.3, 2), 0.0, y)
    near = {"neighbor_heads": 4, "neighbor_rows": 1200}
    settings = {**SMALL, "learning_rate": 1e-9, "model_params": near}
    net = MasaRegressor(**settings).fit(x, y).models_[0].train()
    net.current_batch_indices = rows = torch.arange(1200)
    inputs = net._corpus_inputs(rows)
    with torch.no_grad():
        message = net._messages(inputs, net.nodes.long(), rows, net._tables())[:, 0].numpy()
    copied = np.arange(1200) % 600 < 300
    assert np.corrcoef(message[copied], y[copied])[0, 1] < 0.1


def measured(kind, seed=0):
    """400 inputs, each measured three times: 800 or 1200 different rows."""
    rng = np.random.default_rng(seed)
    x = np.tile(rng.normal(size=(400, 3)), (3, 1))
    y = np.tile(rng.normal(size=400), 3) + 0.5 * rng.normal(size=1200)
    if "zeros" in kind:
        y[rng.random(1200) < 0.3] = 0.0
    if "rounded" in kind:
        y = y.round(1)
    if "copied" in kind:  # every row a second time
        x, y = np.tile(x, (2, 1)), np.tile(y, 2)
    return x, y


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind", ["", "zeros", "rounded", "zeros rounded"])
def test_copies_of_repeated_measurements(kind, seed):
    """Equal rows with several targets, or with a target that many rows share, or
    with rounded ones that agree by chance: they are copies only if copied."""
    assert not search(measured(kind, seed)[0], None, measured(kind, seed)[1], IDENTITY)["copies"]
    x, y = measured(kind + " copied", seed)
    assert search(x, None, y, IDENTITY)["copies"]


def test_nearly_equal_measurements_do_not_pass_for_rounding():
    """Without rounding, equal rows with equal targets are copies, however little the
    others differ."""
    draw = torch.Generator().manual_seed(0)
    y, equal = torch.randn(40, generator=draw), torch.arange(40).repeat(2)
    near = torch.where(torch.arange(40) < 20, 0.0, 1e-3 * torch.rand(40, generator=draw))
    assert gnn._are_copies(equal, torch.cat([y, y + near]))
    assert not gnn._are_copies(equal, torch.cat([y, y + 1e-3 * torch.rand(40, generator=draw)]))


@pytest.mark.parametrize("n", [100, 10_000])
def test_measurements_finer_than_the_rounding_are_no_copies(n):
    """Four in five agree, the others are one unit apart."""
    y, equal = torch.arange(n).float(), torch.arange(n).repeat(2)
    assert not gnn._are_copies(equal, torch.cat([y, y + (torch.arange(n) % 5 == 0)]))


def test_most_people_round_more_than_others():
    group = torch.arange(100)
    unit = (group % 20).float()
    first = torch.where(group < 80, unit, unit + 0.3)
    second = torch.where(group < 80, unit + (group >= 40), (group + 7) % 20 + 0.7)
    assert not gnn._are_copies(group.repeat(2), torch.cat([first, second]))


def test_an_output_that_cannot_tell_has_no_say():
    draw = torch.Generator().manual_seed(0)
    y = torch.randn(100, 1, generator=draw)
    y = torch.cat([y, torch.zeros(100, 1), (y > 0).float()], 1).repeat(2, 1)
    y[:40, 0], y[:40, 2] = torch.randn(40, generator=draw), torch.randint(2, (40,), generator=draw)
    assert gnn._are_copies(torch.arange(100).repeat(2), y)
    assert not gnn._are_copies(torch.arange(100).repeat(2), y[:, 1:])
    # Copies of a class, beside a constant.
    assert gnn._are_copies(torch.arange(100).repeat(2), y[:100, 1:].repeat(2, 1))


def test_rows_that_differ_in_one_output_are_no_copies():
    y = torch.tensor([[0.1, 0.0], [0.5, 0.0], [0.9, 0.0], [0.1, 1.0], [0.5, 1.0], [0.9, 1.0]])
    assert not gnn._are_copies(torch.arange(3).repeat(2), y)
    assert gnn._are_copies(torch.arange(3).repeat(2), y[:3].repeat(2, 1))


def test_an_output_that_equal_rows_share_is_no_evidence():
    """It follows from the inputs, or is zero nearly everywhere."""
    group = torch.arange(100)
    measured = 10.0 * group.repeat(2)
    measured[100:] += (group >= 40).float() + (group >= 88)
    given, rare = 1000.0 * group.repeat(2), torch.zeros(200)
    rare[[0, 100]], rare[[1, 101]] = 1.5, 2.5
    assert not gnn._are_copies(group.repeat(2), measured)
    for other in (given, rare):
        assert not gnn._are_copies(group.repeat(2), torch.stack([measured, other], 1))


@pytest.mark.parametrize("change", ["none", "offset", "outlier"])
def test_the_unit_does_not_depend_on_the_size_of_the_values(change):
    y, equal = 10.0 * torch.arange(100), torch.arange(100).repeat(2)
    more = torch.tensor([0.0, 1.0, 2.0, 3.0]).repeat_interleave(torch.tensor([50, 30, 15, 5]))
    y = torch.cat([y, y + more]) + (2e6 if change == "offset" else 0.0)
    if change == "outlier":
        y[[0, 100]] = 1e18
    assert gnn._are_copies(equal, y)


def test_large_values_are_rounded_too():
    """In float32 the units of the large values are less exact than those of the others."""
    row = torch.arange(10_000)
    y = 5.0 * (row // 10 % 20) + 10_000.0 * (row // 10 % 5 < 2)
    more = torch.tensor([0.0, 0, 0, 1, 1, 1, 1, 1, 2, 2])[row % 10]
    assert not gnn._are_copies(row.repeat(2), torch.cat([y, y + more]) / 10)


def test_rounded_measurements_of_an_id_are_no_copies():
    """The groups are large and narrow, so many of their rows agree."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        ids = np.repeat(np.arange(1, 81), 12)[:, None]
        noise = 0.3 * (rng.laplace(size=960) if seed % 2 else rng.normal(size=960))
        y = (rng.normal(size=81)[ids[:, 0]] + noise).round(1)
        assert not search(None, ids, y, IDENTITY)["copies"]


def test_predictable_classes_are_no_copies():
    """In large groups all rows agree by chance almost never, but classes that follow
    the group often do, and one of many classes rarely equals that of another row."""
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(1, 41), 15)[:, None]
    level = rng.choice([-4.0, 4.0], size=41)[ids[:, 0]]
    y = level + rng.logistic(size=600) > 0
    agree = pd.Series(y).groupby(ids[:, 0]).nunique().eq(1).mean()
    assert 0.3 < agree < 0.9 and not search(None, ids, y.astype(np.float32), SIGMOID)["copies"]
    pairs = np.repeat(np.arange(1, 601), 2)[:, None]
    y = np.where(rng.random(1200) < 0.8, pairs[:, 0] % 50, rng.integers(50, size=1200))
    softmax = {**IDENTITY, "transform_name": "softmax", "n_label_classes": 50}
    assert not search(None, pairs, y, softmax)["copies"]


def test_a_table_without_equal_rows_does_not_ask_for_copies(monkeypatch):
    rng = np.random.default_rng(0)
    ids = rng.integers(40, size=600)
    X = pd.DataFrame({"a": rng.normal(size=600), "id": [f"v{i}" for i in ids]})
    y = ids / 10 + rng.normal(size=600)
    settings = {**SMALL, "model_params": {"neighbor_rows": 64}}
    out = []
    for limit in (-2.0, 2.0):  # equal rows would always or never be copies
        for name in ("_COPIES", "_COPIED_SHARE"):
            monkeypatch.setattr(gnn, name, limit)
        out.append([est(**settings).fit(X, t).predict(X)
                    for est, t in ((MasaRegressor, y), (MasaClassifier, y > 2))])  # fmt: skip
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])


def test_rows_of_one_level_with_little_noise_are_no_copies():
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(1, 41), 15)[:, None]
    y = rng.normal(size=41)[ids[:, 0]] + 0.05 * rng.normal(size=600)
    found = search(None, ids, y, IDENTITY)
    assert not found["copies"] and [k for k, *_ in found["keys"]] == [[0]]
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
    assert [k for k, *_ in search(x, ids[:, None], y + level, IDENTITY)["keys"]] == [[1]]


def test_the_search_for_keys_does_not_see_rows_without_weight():
    rng = np.random.default_rng(1)
    x, ids = rng.normal(size=(800, 1)), rng.integers(1, 41, size=(800, 1))
    y = rng.normal(size=41)[ids[:, 0]] + rng.normal(size=800)
    used = rng.random(800) < 0.5
    given = search(x, ids, y, IDENTITY, torch.from_numpy(used).float())
    alone = search(x[used], ids[used], y[used], IDENTITY)
    assert given == alone and [k for k, *_ in alone["keys"]] == [[1]]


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
