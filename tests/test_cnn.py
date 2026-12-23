"""``model="cnn"``: one kernel over windows of related columns, around a trunk."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from masamlp import MasaClassifier, MasaRegressor
from masamlp.data.dataset import TabularData
from masamlp.models import build_model

SMALL = {"model": "cnn", "n_epochs": 2, "batch_size": 64, "device": "cpu", "random_state": 0,
         "numeric_missing": "indicator"}  # fmt: skip
FEW = {"channels": 4}


def twins(n=600, pairs=4, seed=0):
    """Pairs of columns that follow each other; every second twin is reversed
    and distorted, and the columns are shuffled."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, pairs))
    b = 0.9 * a + math.sqrt(1 - 0.81) * rng.normal(size=(n, pairs))
    distance = np.abs(a - b).sum(1)
    b[:, ::2] = -np.exp(b[:, ::2])
    X = pd.DataFrame(np.column_stack([a, b]), columns=[*"abcdefgh"][: 2 * pairs])
    return X[list(rng.permutation(X.columns))], distance


def mixed(n=300, seed=0):
    X, y = twins(n, 2, seed)
    rng = np.random.default_rng(seed + 1)
    X["g"] = rng.choice(list("uvwxyz"), n)
    X["h"] = rng.choice([str(i) for i in range(30)], n)
    X["one"] = 1.0
    X["again"] = X["a"]
    X["none"] = np.nan
    X.loc[rng.random(n) < 0.2, "b"] = np.nan
    return X, y + (X["g"] == "u") * rng.normal(size=n)


def network(X, y, **params):
    model = MasaRegressor(**SMALL, model_params={**FEW, **params}).fit(X, y)
    return model.model_, model


def inputs(model, X):
    return tuple(torch.from_numpy(a) for a in model.preprocessor_.transform(X))


def windows(net, names, kind=0):
    """``{own column: partners}`` by name for one kind of window."""
    names = [*names, None]
    at = slice(kind * net.per_kind, (kind + 1) * net.per_kind)
    pairs = zip(net.own[at].tolist(), net.partner[at].tolist(), strict=True)
    return {names[j]: {names[k] for k in other} - {None} for j, other in pairs}


def test_every_column_finds_its_twin_whatever_the_order():
    X, y = twins()
    twin = dict(zip("abcdefgh", "efghabcd", strict=True))
    for columns in (list(X), sorted(X), sorted(X, reverse=True)):
        net, _ = network(X[columns], y, kernel_size=2, windows=("related",))
        assert windows(net, columns) == {j: {twin[j]} for j in columns}


def test_a_product_of_unrelated_columns_gets_a_target_window():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(2000, 8))).add_prefix("x")
    y = X["x2"] * X["x5"] + X["x0"] + 0.5 * rng.normal(size=2000)
    net, _ = network(X, y)
    assert not any(windows(net, X, 0).values())  # nothing is related
    found = windows(net, X, 1)
    assert found["x2"] == {"x5"} and found["x5"] == {"x2"} and not found["x0"]


def test_the_readout_equals_a_plain_loop():
    X, y = mixed()
    net, model = network(X, y)
    x_num, x_cat = (a[:5] for a in inputs(model, X))
    z, seen = net.scale(x_num)
    n_num, expected = z.shape[1], []
    for row in range(5):
        hidden = []


        def read(j, row=row):
            if j == net.n_cols:
                return torch.zeros(8), 0.0, 0.0
            if j < n_num:
                known = float(seen[row, j])
                return z[row, j] * net.value + (1 - known) * net.missing, z[row, j], known
            at = int(x_cat[row, j - n_num]) + int(net.offsets[j - n_num])
            return net.category.weight[at], net.code[at], 1.0

        for p, own in enumerate(net.own.tolist()):
            token, a, known = read(own)
            tokens, sums, differences = [token], [], []
            for k, j in enumerate(net.partner[p].tolist()):
                token, b, other = read(j)
                b = b * net.sign[p, k]
                tokens.append(token)
                sums.append((a + b) * net.gain_sum[p, k] * known * other)
                differences.append((a - b) * net.gain_diff[p, k] * known * other)
            read_in = torch.cat([*tokens, torch.tensor([*sums, *differences])])
            hidden.append(F.silu(read_in @ net.kernel * net.fill[p] + net.shift[p]))
        hidden = torch.stack(hidden)
        pooled = (net.profile.T @ hidden).flatten() / math.sqrt(len(hidden))
        expected.append(torch.cat([pooled, hidden.max(0).values]))
    with torch.no_grad():
        torch.testing.assert_close(net._read(x_num, x_cat), torch.stack(expected), rtol=1e-4,
                                   atol=1e-4)  # fmt: skip


def test_contrasts_are_whitened_and_blind_to_imputed_values():
    X, y = twins(3000)
    X.iloc[:600, 0] = np.nan
    net, model = network(X, y, channels=0, windows=("related",), kernel_size=2)
    r = net._read(*inputs(model, X)).detach()
    j = net.own.tolist().index(0)
    assert (r[:600, [2 * j, 2 * j + 1]] == 0).all()
    assert r[600:].std(0)[: 2 * len(X.columns)].sub(1).abs().max() < 0.15


def test_columns_that_say_nothing_are_harmless():
    X, y = mixed()
    net, model = network(X, y)
    assert np.isfinite(model.predict(X)).all()
    x_num, _ = inputs(model, X)
    z, _ = net.scale(x_num)
    constant = x_num.std(0) == 0
    assert constant.any() and (z[:, constant] == 0).all()


@pytest.mark.parametrize("trunk", ["realmlp", "tabm", "grn"])
@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_small_and_odd_tables_fit_and_reload(trunk, mode, tmp_path):
    X, y = mixed(120)
    tables = [X, X[["a", "c"]], X[["a"]], X[["g", "h"]], X[["g"]]]
    params = {**FEW, "trunk": trunk, "trunk_params": {"k": 2, "d": 16} if trunk == "tabm" else {}}
    settings = {**SMALL, "n_epochs": 1, "n_ens": 2, "ens_mode": mode, "model_params": params}
    for i, table in enumerate(tables):
        model = MasaRegressor(**settings).fit(table, y)
        a, b = (net.partner for net in model.models_)
        assert torch.equal(a, b)
        model.save_model(tmp_path / str(i))
        again = MasaRegressor.load_model(tmp_path / str(i)).predict(table)
        assert np.isfinite(again).all()
        np.testing.assert_array_equal(model.predict(table), again)
    for classes in (2, 3):
        proba = MasaClassifier(**settings).fit(X, np.arange(120) % classes).predict_proba(X)
        assert proba.shape == (120, classes) and np.isfinite(proba).all()


def test_the_distance_between_twins_is_learned():
    X, y = twins(1200)
    X_new, y_new = twins(1200, seed=1)
    settings = {**SMALL, "n_epochs": 12, "learning_rate": 0.01}
    r2 = {}
    for model, params in (("realmlp", {}), ("cnn", {"channels": 16}), ("cnn", {"channels": 0})):
        est = MasaRegressor(**{**settings, "model": model}, model_params=params).fit(X, y)
        X_new = X_new[X.columns]
        error = np.mean((est.predict(X_new) - y_new) ** 2)
        r2[model, params.get("channels")] = 1 - error / y_new.var()
    assert r2["cnn", 16] > 0.6 and r2["cnn", 0] > 0.3
    assert r2["realmlp", None] < r2["cnn", 0]


def test_rows_without_weight_and_the_order_of_the_rows_do_not_matter():
    X, y = twins(500)
    noise = pd.DataFrame(np.random.default_rng(3).normal(size=(500, 8)), columns=X.columns)
    both, target = pd.concat([X, noise]), np.concatenate([y, 100 * noise["a"]])
    weight = np.repeat([1.0, 0.0], 500)
    settings = {**SMALL, "numeric_scaler": "none", "target_standardize": False}
    fitted = [MasaRegressor(**settings, model_params=FEW).fit(*args).model_ for args in (
        (X, y), (both, target, weight), (X[::-1], y[::-1]))]  # fmt: skip
    for other in fitted[1:]:
        assert torch.equal(fitted[0].partner, other.partner)
        torch.testing.assert_close(fitted[0].gain_diff, other.gain_diff, rtol=1e-3, atol=1e-3)


def test_a_sorted_table_is_read_at_random():
    """The size of the readout must not come from the first rows alone."""
    n = 20_000
    x = torch.sort(torch.randn(n, 2, generator=torch.Generator().manual_seed(0)), 0).values
    none = torch.empty(n, 0, dtype=torch.int64)
    stds = []
    for rows in (torch.arange(n), torch.randperm(n, generator=torch.Generator().manual_seed(1))):
        torch.manual_seed(0)
        net = build_model("cnn", {**FEW, "windows": ("related",)}, 2, [], 1)
        net.fit_init(TabularData(x_num=x[rows], x_cat=none, y=x[rows, :1], weight=None))
        stds.append(net.std)
    assert (stds[0] / stds[1] - 1).abs().max() < 0.1


def test_kernel_size_one_and_random_windows_are_controls():
    X, y = twins()
    alone, _ = network(X, y, kernel_size=1)
    assert alone.kernel.shape[0] == 8 and alone.partner.shape[1] == 0
    drawn, _ = network(X, y, windows=("random", "random"))
    first, second = windows(drawn, X, 0), windows(drawn, X, 1)
    assert first != second and all(len(other) == 2 for other in first.values())


def test_the_windows_can_be_read():
    X, y = twins()
    net, _ = network(X, y, kernel_size=2)
    kinds = {(w["kind"], w["own"], w["partners"]) for w in net.window_list()}
    twin = dict(zip("abcdefgh", "efghabcd", strict=True))
    names = list(X)
    for j, name in enumerate(names):
        assert ("related", j, (names.index(twin[name]),)) in kinds


def test_members_share_the_search(monkeypatch):
    from masamlp.models.cnn import TabularCNN

    calls, choose = [], TabularCNN._choose_windows
    monkeypatch.setattr(TabularCNN, "_choose_windows",
                        lambda self, *a: calls.append(1) or choose(self, *a))  # fmt: skip
    X, y = twins()
    model = MasaRegressor(**SMALL, n_ens=3, model_params=FEW).fit(X, y)
    assert len(calls) == 1
    assert all(torch.equal(net.partner, model.model_.partner) for net in model.models_)


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"trunk": "tabr"}, "trunk"),
        ({"trunk": "cnn"}, "trunk"),
        ({"trunk_params": {"tower_groups": [[0]]}}, "tower_groups"),
        ({"windows": ("near",)}, "windows"),
        ({"windows": ()}, "windows"),
        ({"windows": "related"}, "windows"),
        ({"kernel_size": 0}, "kernel_size"),
        ({"channels": 0, "kernel_size": 1}, "kernel_size"),
        ({"channels": -1}, "channels"),
    ],
)
def test_mistakes_are_reported(params, words):
    X, y = twins(100)
    with pytest.raises(ValueError, match=words):
        MasaRegressor(**SMALL, model_params=params).fit(X, y)


def test_neither_wrapper_accepts_the_other_as_its_trunk():
    X, y = twins(100)
    with pytest.raises(ValueError, match="trunk"):
        MasaRegressor(**{**SMALL, "model": "gnn"}, model_params={"trunk": "cnn"}).fit(X, y)
