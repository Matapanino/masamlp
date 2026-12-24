"""``model="cnn"``: one kernel over windows of related columns, around a trunk."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from scipy.stats import norm, rankdata

from masamlp import MasaClassifier, MasaRegressor
from masamlp.data.dataset import TabularData
from masamlp.models import build_model
from masamlp.models.cnn import find_windows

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
    follows = np.round(X["a"] + 0.5 * rng.normal(size=n)).clip(-2, 3) + 2
    X["g"] = np.array(list("uvwxyz"))[follows.astype(int)]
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


def windows(net, kind="related"):
    """``{own column: partners}`` for one kind of window."""
    return {w["own"]: set(w["partners"]) for w in net.window_list() if w["kind"] == kind}


def search(X, y=None, weight=None, cats=(), **params):
    """The windows of plain arrays, by position."""
    as_tensor = lambda a, kind: torch.as_tensor(np.asarray(a), dtype=kind)  # noqa: E731
    n = len(X)
    y = np.zeros(n) if y is None else np.asarray(y)
    found = find_windows(
        as_tensor(X, torch.float32),
        as_tensor(cats, torch.int64).T if len(cats) else torch.empty(n, 0, dtype=torch.int64),
        torch.as_tensor(y, dtype=torch.float32 if y.dtype.kind == "f" else torch.int64),
        None if weight is None else as_tensor(weight, torch.float32),
        params,
    )
    at = {}
    for kind, own, other in found["windows"]:
        at.setdefault(kind, {})[own] = set(other)
    return at


def test_every_column_finds_its_twin_whatever_the_order():
    X, y = twins()
    twin = dict(zip("abcdefgh", "efghabcd", strict=True))
    for columns in (list(X), sorted(X), sorted(X, reverse=True)):
        net, _ = network(X[columns], y, kernel_size=2)
        assert windows(net) == {j: {twin[j]} for j in columns}


def test_a_product_of_unrelated_columns_gets_a_target_window():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(2000, 8))).add_prefix("x")
    y = X["x2"] * X["x5"] + X["x0"] + 0.5 * rng.normal(size=2000)
    net, _ = network(X, y)
    assert windows(net, "target") == {"x2": {"x5"}, "x5": {"x2"}} and not windows(net)


def test_the_closest_twins_are_no_copies():
    rng = np.random.default_rng(0)
    a = rng.normal(size=3000)
    close = a + 0.02 * rng.normal(size=3000)
    X = np.column_stack([a, close, rng.normal(size=3000), a])
    assert search(X)["related"] == {0: {1}, 1: {0, 3}, 3: {1}}
    # ... and their difference is worth as much as any other input.
    frame = pd.DataFrame(X[:, :3], columns=["a", "b", "c"])
    net, model = network(frame, np.abs(a - close), channels=0)
    read = net._read(*inputs(model, frame)).detach()
    assert (read.std(0) - 1).abs().max() < 0.1
    assert abs(np.corrcoef(read[:, 0], close - a)[0, 1]) > 0.95


def test_a_table_without_related_columns_trains_the_plain_trunk():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(800, 12))).add_prefix("x")
    X["g"] = rng.choice(list("uvwxyz"), 800)
    y = X["x0"] + rng.normal(size=800)
    for trunk, own in (("realmlp", {}), ("realmlp", {"init_mode": "std+he5"}), ("tabm", {})):
        plain = MasaRegressor(**{**SMALL, "model": trunk}, model_params=own).fit(X, y)
        for channels in (0, 4):
            params = {"channels": channels, "trunk": trunk, "trunk_params": own}
            model = MasaRegressor(**SMALL, model_params=params).fit(X, y)
            assert model.model_.window_list() == []
            np.testing.assert_array_equal(plain.predict(X), model.predict(X))


def test_added_inputs_do_not_shrink_the_columns():
    """The trunk's first layer divides by the root of the number of its
    inputs: the readouts must not count."""
    found = {"windows": [["related", 0, [1]]], "codes": []}
    x, _none = torch.randn(50, 5), torch.empty(50, 0, dtype=torch.int64)
    for trunk in ("realmlp", "realm"):
        torch.manual_seed(0)
        net = build_model("cnn", {**FEW, "trunk": trunk, "found_windows": found}, 5, [], 1)
        first = net.trunk.trunk[0]
        assert first.weight.shape[0] == 5 + 4 * 2
        read = torch.zeros(50, 4 * 2)
        inner = first(torch.cat([x, read], 1) if trunk == "realmlp"
                      else torch.cat([x, read], 1)[:, None])  # fmt: skip
        torch.testing.assert_close(
            (inner - first.bias).reshape(50, -1)[:, :256], x @ first.weight[:5] / math.sqrt(5)
        )


def test_noise_finds_no_partner():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(2000, 20)), rng.normal(size=2000)
    assert search(X, y) == {}
    # Few rows know both numbers of a pair.
    gone = rng.random((2000, 20)) < 0.8
    flags = np.where(gone, 1.0, -1.0)
    X = np.column_stack([np.where(gone, 0.0, X), flags])
    assert search(X, y, missing_idx=list(range(20))) == {}
    # Rare categories meet once by chance.
    many = [rng.integers(1, 300, 2000) for _ in range(6)]
    assert search(X[:, :1], y, cats=many) == {}
    # So do rare ones that were encoded as numbers before, whatever the two values.
    for _ in range(5):
        rare = rng.random((2000, 60)) < 0.01
        assert search(np.where(rare, 3.0, -1.0), y) == {}
        assert search(np.where(rare, -1.0, 3.0), y, windows=("related",)) == {}


def test_many_targets_raise_the_bar():
    rng = np.random.default_rng(0)
    for _ in range(12):
        X, y = rng.normal(size=(1000, 5)), rng.normal(size=(1000, 32))
        assert search(X, y, windows=("target",)) == {}


def test_the_bar_is_no_higher_than_noise_requires():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 20))
    X[:, 7] += 0.17 * X[:, 3]
    assert search(X)["related"] == {3: {7}, 7: {3}}
    # In a long table a relation can be certain and too weak to matter.
    X = rng.normal(size=(20_000, 5))
    X[:, 1] += 0.06 * X[:, 3]
    assert search(X) == {}


def test_a_product_of_twins_is_measured_by_what_its_squares_leave():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 10))
    X[:, 5] = 0.95 * X[:, 1] + math.sqrt(1 - 0.95**2) * X[:, 5]
    y = 3 * np.abs(X[:, 1] - X[:, 5]) + rng.normal(size=2000)
    assert search(X, y, windows=("target",))["target"] == {1: {5}, 5: {1}}


def test_a_shared_category_does_not_hide_a_relation():
    rng = np.random.default_rng(0)
    city = rng.integers(0, 9, 3000)
    country = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3])[city]  # country 0 has one city
    none = np.empty((3000, 0))
    assert search(none, cats=[country, city])["related"] == {0: {1}, 1: {0}}
    renamed = np.array([3, 1, 0, 2, 5, 4, 7, 8, 6])[city]
    assert search(none, cats=[renamed, city]) == {}


def test_every_class_and_every_output_can_choose():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 8))
    outputs = rng.normal(size=(4000, 6))
    outputs[:, 5] += 2 * X[:, 1] * X[:, 6]
    assert search(X, outputs, windows=("target",))["target"] == {1: {6}, 6: {1}}
    rare = np.where(X[:, 1] * X[:, 6] > 1.2, 7, rng.integers(0, 7, 4000))
    assert search(X, rare, windows=("target",))["target"] == {1: {6}, 6: {1}}


def test_outliers_in_the_target_do_not_hide_a_product():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 8))
    y = X[:, 1] * X[:, 6] + 0.5 * rng.normal(size=3000)
    y[:15] += 300 * rng.normal(size=15)
    assert search(X, y)["target"] == {1: {6}, 6: {1}}


def test_weights_count_in_the_choice():
    rng = np.random.default_rng(0)
    X, noise = rng.normal(size=(3000, 5)), rng.normal(size=(3000, 5))
    noise[:, 4] = noise[:, 3]
    noise = noise + 0.1 * rng.normal(size=(3000, 5))
    both, weight = np.vstack([X, noise]), np.repeat([1.0, 1e-6], 3000)
    assert search(both)["related"] == {3: {4}, 4: {3}}
    assert search(both, weight=weight) == {}


def test_a_column_is_no_partner_of_its_own_parts():
    """One-hot categories, and a missing indicator."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=600), "g": rng.choice(list("uvw"), 600)})
    X.loc[X["a"] > 1.0, "a"] = np.nan
    model = MasaRegressor(**SMALL, cat_encoding="onehot", model_params=FEW).fit(X, X.index * 1.0)
    assert not windows(model.model_)


def test_the_score_map_is_exact_in_the_tails():
    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    X = pd.DataFrame({"a": np.exp(2 * x), "b": x + 0.3 * rng.normal(size=4000)})
    X["c"] = X["b"].clip(lower=0)  # half of the rows share the lowest value
    net, model = network(X, x)
    z = net.scale(inputs(model, X)[0])[0].numpy()
    exact = norm.ppf((rankdata(X, axis=0) - 0.5) / len(X))
    exact = (exact - exact.mean(0)) / exact.std(0)
    off = np.abs(z - exact)
    assert off[:, :2].max() < 0.5 and (off.mean(0) < [0.01, 0.01, 0.08]).all()
    far = X.assign(a=1e9)
    assert net.scale(inputs(model, far)[0])[0][:, 0].max() <= z[:, 0].max()


def test_a_category_stands_for_the_mean_of_its_number():
    rng = np.random.default_rng(0)
    g = rng.integers(0, 12, 2400)
    X = pd.DataFrame({"x": rng.normal(size=12)[g] + 0.3 * rng.normal(size=2400), "g": g})
    X["g"] = "level" + X["g"].astype(str)
    X.loc[:600, "x"] = np.nan
    net, model = network(X, rng.normal(size=2400), channels=0)
    x_num, x_cat = inputs(model, X)
    z, seen = (a[:, 0].numpy() for a in net.scale(x_num))
    groups = pd.Series(z[seen > 0]).groupby(x_cat[:, 0].numpy()[seen > 0])
    means = (groups.sum() / (groups.size() + 10)).loc[x_cat[:, 0].numpy()].to_numpy()
    np.testing.assert_allclose(
        net.code[x_cat[:, 0]], (means - means.mean()) / means.std(), rtol=1e-3, atol=1e-3
    )
    read = net._read(x_num, x_cat).numpy()
    assert (read[seen == 0] == 0).all() and np.abs(read[seen > 0].std(0) - 1).max() < 0.1


def test_every_parameter_is_in_one_group():
    X, y = mixed()
    for channels in (0, 4):
        net, _ = network(X, y, channels=channels)
        ids = [id(p) for group in net.param_groups() for p in group["params"]]
        assert sorted(ids) == sorted(id(p) for p in net.parameters())


def test_the_readout_starts_small_and_even():
    X, y = twins(2000)
    trunk = {"init_mode": "std+he5", "zero_init_output": False}
    net, model = network(X, y, channels=16, trunk_params=trunk)
    torch.manual_seed(0)
    fresh = build_model("cnn", model.resolved_model_params_, 8, [], 1)
    x_num, x_cat = inputs(model, X)
    fresh.output_layer.bias.data.fill_(3.0)
    first = fresh.trunk.trunk[0].bias.clone()
    fresh.fit_init(TabularData(x_num=x_num, x_cat=x_cat, y=x_num[:, :1], weight=None))
    read = fresh._scaled(fresh._read(x_num, x_cat)).detach()
    size = 0.3 * math.sqrt(8 / (16 * 2))
    torch.testing.assert_close(read.std(0), torch.full((16 * 2,), size), rtol=0.05, atol=0.0)
    assert read.mean(0).abs().max() < 1e-4
    assert (fresh.output_layer.bias == 3.0).all()
    assert not torch.equal(first, fresh.trunk.trunk[0].bias)  # the trunk saw the readouts


def test_more_columns_than_windows():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(1500, 100))
    noise = np.where(np.arange(100) < 36, 1.0, 0.3)
    X = np.column_stack([a, a + noise * rng.normal(size=(1500, 100))])
    found = search(X, kernel_size=2)["related"]  # the closest pairs
    assert found == {j: {(j + 100) % 200} for j in range(200) if j % 100 >= 36}


@pytest.mark.parametrize("tokens", [False, True])
def test_the_readout_equals_a_plain_loop(tokens):
    """Contrasts where a number stands for both columns, tokens elsewhere."""
    X, y = mixed()
    if tokens:  # two categories that go together and with no number
        rng = np.random.default_rng(5)
        k = rng.integers(0, 4, len(X))
        X["k"] = np.array(list("ABCD"))[k]
        X["m"] = np.array(list("EFGH"))[np.where(rng.random(len(X)) < 0.8, k, 0)]
    net, model = network(X, y)
    x_num, x_cat = (a[:5] for a in inputs(model, X))
    z, seen = net.scale(x_num)
    used = x_cat[:, net.categories]
    names = {w["own"]: w["partners"] for w in net.window_list()}
    assert "g" in names and ("k" in names) == net.tokens == tokens
    assert len({len(other) for other in names.values()}) == 2
    n_num, expected, filled = z.shape[1], [], torch.zeros(len(net.own))
    net.share.data = torch.linspace(0.5, 1.5, net.n_windows)
    empty = (torch.zeros(8), None, 0.0)
    for row in range(5):
        hidden = []

        def read(j, row=row):
            """The token of a column, the number that stands for it, whether it is known."""
            if j < n_num:
                known = float(seen[row, j])
                token = z[row, j] * net.value + (1 - known) * net.missing if tokens else None
                return token, z[row, j], known
            at = int(used[row, j - n_num]) + int(net.offsets[j - n_num])
            number = net.code[at] if net.code_of[j - n_num] is not None else None
            return net.category.weight[at] if tokens else None, number, 1.0

        for p, own in enumerate(net.own.tolist()):
            mine, a, known = read(own)
            partners, contrasts, blind = [], [], False
            for k, j in enumerate(net.partner[p].tolist()):
                token, b, other = empty if j == net.n_cols else read(j)
                compare = a is not None and b is not None
                blind |= j < net.n_cols and not compare
                partners.append(token if j < net.n_cols and not compare else torch.zeros(8))
                difference = (a - b * net.sign[p, k]) * net.gain[p, k] if compare else 0.0
                contrasts.append(difference * known * other)
            read_in = [mine if blind else torch.zeros(8), *partners] if tokens else []
            read_in = torch.cat([*read_in, torch.tensor(contrasts)])
            hidden.append(F.silu(read_in @ net.kernel * net.fill[p]))
            filled[p] = max(filled[p], (read_in != 0).sum())
        hidden = torch.stack(hidden)
        mean = net.share @ hidden / math.sqrt(len(hidden))
        expected.append(torch.cat([mean, hidden.max(0).values]))
    with torch.no_grad():
        torch.testing.assert_close(net._read(x_num, x_cat), torch.stack(expected), rtol=1e-4,
                                   atol=1e-4)  # fmt: skip
    # The kernel divides by the root of the number of inputs a window has.
    torch.testing.assert_close(net.fill, filled.rsqrt())


def test_contrasts_are_whitened_and_blind_to_imputed_values():
    X, y = twins(3000)
    gone = X.columns[0]
    X.loc[:599, gone] = np.nan
    net, model = network(X, y, channels=0, kernel_size=2, windows=("related",))
    read = net._read(*inputs(model, X)).detach()
    # The differences of four pairs, each once.
    twin = dict(zip("abcdefgh", "efghabcd", strict=True))
    names = [*X.columns]
    pairs = sorted({tuple(sorted((j, names.index(twin[n])))) for j, n in enumerate(names)})
    assert read.shape == (3000, 4)
    k = [0 in pair for pair in pairs].index(True)
    assert (read[:600, k] == 0).all()
    assert (read[600:].std(0) - 1).abs().max() < 0.1


def test_columns_that_say_nothing_get_no_window():
    X, y = mixed()
    _, model = network(X, y)
    assert np.isfinite(model.predict(X)).all()
    used = {j for w in model.model_.window_list() for j in (w["own"], *w["partners"])}
    assert not used & {"one", "none", "h"} and {"a", "g"} <= used


@pytest.mark.parametrize("trunk", ["realmlp", "tabm", "grn"])
@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_small_and_odd_tables_fit_and_reload(trunk, mode, tmp_path):
    X, y = mixed(120)
    tables = [X, X[["a", "c"]], X[["a"]], X[["g", "h"]], X[["g"]]]
    params = {**FEW, "trunk": trunk, "trunk_params": {"k": 2, "d": 16} if trunk == "tabm" else {}}
    settings = {**SMALL, "n_epochs": 1, "n_ens": 2, "ens_mode": mode, "model_params": params}
    for i, table in enumerate(tables):
        model = MasaRegressor(**settings).fit(table, y)
        a, b = (net.window_list() for net in model.models_)
        assert a == b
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
        assert fitted[0].window_list() == other.window_list() != []
        torch.testing.assert_close(fitted[0].gain, other.gain, rtol=1e-3, atol=1e-3)


def test_a_sorted_table_is_read_at_random():
    """The size of the readout must not come from the first rows alone."""
    n = 20_000
    x = torch.randn(n, 2, generator=torch.Generator().manual_seed(0))
    x[:, 1] = x[:, 0] + 0.5 * x[:, 1].sort().values  # sorted by how far the two are apart
    found = {"windows": [["related", 0, [1]], ["related", 1, [0]]], "codes": []}
    none = torch.empty(n, 0, dtype=torch.int64)
    stds = []
    mixed_up = torch.randperm(n, generator=torch.Generator().manual_seed(1))
    in_order, even = torch.arange(n), torch.ones(n)
    for rows, weight in ((mixed_up, None), (in_order, None), (in_order, even)):
        torch.manual_seed(0)
        net = build_model("cnn", {**FEW, "found_windows": found}, 2, [], 1)
        net.fit_init(TabularData(x_num=x[rows], x_cat=none, y=x[rows, :1], weight=weight))
        stds.append(net.std)
    for other in stds[1:]:
        assert (other / stds[0] - 1).abs().max() < 0.2


def test_kernel_size_one_and_random_windows_are_controls():
    X, y = twins()
    alone, _ = network(X, y, kernel_size=1)
    assert alone.kernel.shape[0] == 8 and windows(alone) == {name: set() for name in X}
    drawn, _ = network(X, y, windows=("random", "random"))
    kinds = [(w["own"], w["partners"]) for w in drawn.window_list()]
    assert len(kinds) == 16 and kinds[:8] != kinds[8:]
    assert all(len(other) == 2 and own not in other for own, other in kinds)


def test_members_share_the_search(monkeypatch):
    from masamlp.models import cnn

    calls = {"find": 0, "fit": 0}
    find, fit = cnn.find_windows, cnn.TabularCNN._fit_contrasts

    def count(name, function):
        def counted(*args):
            calls[name] += 1
            return function(*args)

        return counted

    monkeypatch.setattr(cnn, "find_windows", count("find", find))
    monkeypatch.setattr(cnn.TabularCNN, "_fit_contrasts", count("fit", fit))
    X, y = twins()
    model = MasaRegressor(**SMALL, n_ens=3, model_params=FEW).fit(X, y)
    assert calls == {"find": 1, "fit": 1}
    first, *others = model.models_
    for net in others:
        assert torch.equal(net.gain, first.gain) and not torch.equal(net.std, first.std)


@pytest.mark.parametrize("sizes", [(2, 4), (4, 2)])
def test_members_may_differ_in_the_size_of_their_windows(sizes):
    """The search can find the same pairs for both, stored in tables of different widths."""
    X, y = twins()
    members = [{"model_params": {"kernel_size": k}} for k in sizes]
    settings = {**SMALL, "n_ens": 2, "member_params": members}
    model = MasaRegressor(**settings, model_params={**FEW, "windows": ["related"]}).fit(X, y)
    first, second = model.models_
    assert first.window_list() == second.window_list() != []
    assert [net.partner.shape[1] for net in model.models_] == [k - 1 for k in sizes]
    torch.testing.assert_close(first.gain[:, 0], second.gain[:, 0])
    assert all((net.gain[:, 1:] == 0).all() for net in model.models_)  # no partner there
    assert np.isfinite(model.predict(X)).all()


def test_training_goes_on_with_the_same_windows():
    X, y = twins()
    start = MasaRegressor(**SMALL, model_params=FEW).fit(X, y)
    shuffled = X.apply(lambda c: c.sample(frac=1, random_state=0).to_numpy())
    settings = {**SMALL, "n_epochs": 1, "learning_rate": 0.0}
    again = MasaRegressor(**settings, model_params=FEW).fit(shuffled, y, init_model=start)
    assert again.model_.window_list() == start.model_.window_list() != []
    np.testing.assert_allclose(again.predict(X), start.predict(X), rtol=1e-5)


@pytest.mark.parametrize(
    ("params", "words"),
    [
        ({"trunk": "tabr"}, "trunk"),
        ({"trunk": "cnn"}, "trunk"),
        ({"trunk_params": {"tower_groups": [[0]]}}, "tower_groups"),
        ({"trunk": "tabm", "trunk_params": {"variant": "full", "mixture_alpha": 0.5}}, "loss"),
        ({"trunk": "tabm", "trunk_params": {"variant": "full", "brier_coefficient": 1.0}}, "loss"),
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


def test_a_trunk_that_cannot_train_vectorized_says_so():
    X, y = twins(100)
    params = {**FEW, "trunk": "realm", "trunk_params": {"k": 2}}
    settings = {**SMALL, "model_params": params, "n_epochs": 1, "n_ens": 2}
    assert len(MasaRegressor(**settings).fit(X, y).models_) == 2
    with pytest.raises(ValueError, match="opts out of ens_mode='vectorized'"):
        MasaRegressor(**settings, ens_mode="vectorized").fit(X, y)


@pytest.mark.parametrize("name", ["cnn", "gnn"])
def test_the_flags_of_a_registered_trunk_count(name):
    from masamlp.core.device import resolve_amp
    from masamlp.models import _MODEL_REGISTRY, register_model

    class Flagged(torch.nn.Module):
        amp_auto = False

        def __init__(self, embedding, out_dim):
            super().__init__()
            self.embedding = embedding
            self.output_layer = torch.nn.Linear(embedding.d_out, out_dim)

        def forward(self, x_num, x_cat):
            return self.output_layer(self.embedding(x_num, x_cat))

    register_model("flagged")(Flagged)
    try:
        net = build_model(name, {"trunk": "flagged"}, 3, [], 1, None)
        assert resolve_amp("auto", torch.device("xla"), net) == (False, None)
        Flagged.computes_loss = True
        with pytest.raises(ValueError, match="loss of its own"):
            build_model(name, {"trunk": "flagged"}, 3, [], 1, None)
    finally:
        del _MODEL_REGISTRY["flagged"]
    plain = build_model(name, {}, 3, [], 1, None)
    assert resolve_amp("auto", torch.device("xla"), plain) == (True, torch.bfloat16)
