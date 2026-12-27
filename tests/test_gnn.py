"""``model="gnn"``: messages from rows that share a value and from near rows."""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor, realmlp_td_params
from masamlp.models import gnn
from masamlp.models.gnn import TabularGNN

SMALL = {"model": "gnn", "n_epochs": 3, "batch_size": 64, "device": "cpu", "random_state": 0}
NEAR = {"neighbor_heads": 4}
LEARNED = {**SMALL, "model_params": NEAR}  # with neighborhoods


def id_table(n=400, n_ids=80, effect=2.0, seed=0):
    """Two numbers, and an id whose hidden level shifts the target."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(n_ids, size=n)
    x = rng.normal(size=(n, 2))
    level = np.random.default_rng(99).normal(size=n_ids) * effect
    logit = x[:, 0] + level[ids]
    frame = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "id": [f"v{i}" for i in ids]})
    return frame, logit, (logit + rng.logistic(size=n) > 0).astype(int)


def network(model, member=0) -> TabularGNN:
    return model.models_[member]


def inputs(model, X):
    x_num, x_cat = model.preprocessor_.transform(X)
    return torch.from_numpy(x_num), torch.from_numpy(x_cat)


def test_binary_multiclass_and_regression_fit_and_predict():
    X, logit, y = id_table()
    assert MasaClassifier(**LEARNED).fit(X, y).predict_proba(X).shape == (400, 2)
    three = np.digitize(logit, [-1, 1])
    proba = MasaClassifier(**LEARNED).fit(X, three).predict_proba(X)
    np.testing.assert_allclose(proba.sum(1), 1, atol=1e-5)
    assert MasaRegressor(**LEARNED).fit(X, logit).predict(X).shape == (400,)
    two = np.column_stack([logit, -logit])
    assert MasaRegressor(**LEARNED).fit(X, two).predict(X).shape == (400, 2)


def message(net, x_num, x_cat, tables, row=None):
    """The message to one row: corpus row ``row`` itself, or a new row."""
    rows = None if row is None else torch.tensor([row])
    nodes = net._nodes(x_num, x_cat) if rows is None else net.nodes[rows].long()
    inputs = net._inputs(x_num, x_cat, nodes, rows)
    with torch.no_grad():
        return net._messages(inputs, nodes, rows, tables)


def fitted(n=200, n_ids=40, **params):
    X, _, y = id_table(n, n_ids)
    model = MasaClassifier(**SMALL, model_params=params).fit(X, y)
    model.predict_proba(X)
    torch.manual_seed(0)  # the tests draw residuals next
    return network(model)


def test_a_training_row_gets_what_it_would_get_as_a_new_row():
    net = fitted()
    for row in (0, 7, 101):
        keep = torch.arange(200) != row
        x_num, x_cat = net.cand_x_num[[row]], net.cand_x_cat[[row]]
        residual, slope = torch.randn(200, 1), torch.rand(200, 1) + 0.1
        # Both corpora must be centered already, or the shift differs.
        residual[keep] -= residual[keep].mean()
        residual[row] = 0.0
        without = copy.deepcopy(net)
        without.set_candidates(net.cand_x_num[keep], net.cand_x_cat[keep], net.cand_y[keep])
        without._read_corpus()
        torch.testing.assert_close(
            message(net, x_num, x_cat, net._sum_messages(residual, slope), row),
            message(without, x_num, x_cat, without._sum_messages(residual[keep], slope[keep])),
            atol=1e-5, rtol=1e-4,
        )  # fmt: skip


def test_the_own_residual_does_not_reach_the_own_message():
    net = fitted()
    tables = net._sum_messages(torch.randn(200, 1), torch.full((200, 1), 0.2))
    x_num, x_cat = net.cand_x_num[[5]], net.cand_x_cat[[5]]
    before = message(net, x_num, x_cat, tables, 5)
    tables["r"][5] += 1.0
    tables["total_r"][net.nodes[5].long()] += 1.0
    torch.testing.assert_close(message(net, x_num, x_cat, tables, 5), before)
    assert (message(net, x_num, x_cat, tables) > before).all()  # a new row does see it
    assert all(entry["weight"] >= 0 for entry in net.connections())


def twice(X, y):
    return pd.concat([X, X], ignore_index=True), np.concatenate([y, y])


def test_the_copies_of_a_row_are_left_out_with_it():
    X, _, y = id_table(200, 40)
    model = MasaClassifier(**LEARNED).fit(*twice(X, y))
    model.predict_proba(X)
    net = network(model)
    assert net.keys
    torch.manual_seed(0)
    for row in (0, 7, 101):
        keep = torch.arange(400) % 200 != row
        x_num, x_cat = net.cand_x_num[[row]], net.cand_x_cat[[row]]
        residual, slope = torch.randn(200, 1).repeat(2, 1), torch.rand(200, 1).repeat(2, 1) + 0.1
        residual[keep] -= residual[keep].mean()
        residual[~keep] = 0.0
        without = copy.deepcopy(net)
        without.set_candidates(net.cand_x_num[keep], net.cand_x_cat[keep], net.cand_y[keep])
        without._read_corpus()
        rows = torch.tensor([row])
        counted = net._inputs(x_num, x_cat, net.nodes[rows].long(), rows)[0]
        new = without._inputs(x_num, x_cat, without._nodes(x_num, x_cat), None)[0]
        torch.testing.assert_close(counted, new)
        torch.testing.assert_close(
            message(net, x_num, x_cat, net._sum_messages(residual, slope), row),
            message(without, x_num, x_cat, without._sum_messages(residual[keep], slope[keep])),
            atol=1e-5, rtol=1e-4,
        )  # fmt: skip


def test_copies_do_not_make_a_number_repeat():
    """Every value of a continuous column occurs twice if every row does."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 3)), columns=["a", "b", "c"])
    y = rng.normal(size=300)
    model = MasaRegressor(**SMALL, model_params={"pair_keys": False}).fit(*twice(X, y))
    assert not network(model).key_columns


def test_equal_rows_with_targets_of_their_own_inform_each_other():
    """An id and nothing else: its rows are equal, and are no copies."""
    X, _, y = id_table(600, 40)
    net = network(MasaClassifier(**LEARNED).fit(X[["id"]], y))
    assert net.key_columns == [(0,)] and not net.copies


def test_copies_are_told_from_rows_that_agree():
    equal = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3])
    level = torch.tensor([1.0, 1, 1, -2, -2, 5, 0.5, 0.5, 0.5, 0.5])[:, None]
    assert gnn._are_copies(equal, level)
    assert not gnn._are_copies(equal, level + 0.01 * torch.randn(10, 1))
    assert not gnn._are_copies(torch.arange(10), level)  # no equal rows at all


def test_a_start_from_a_fitted_model_looks_for_copies_in_the_new_rows():
    X, _, y = id_table(200, 40)
    first = MasaClassifier(**LEARNED).fit(X, y)
    second = MasaClassifier(**LEARNED).fit(*twice(X, y), init_model=first)
    assert not network(first).copies and network(second).copies
    assert network(first).key_columns == network(second).key_columns


def test_noise_labels_do_not_look_learnable(monkeypatch):
    """With labels that nothing explains, the training rows must not score well."""
    monkeypatch.setattr(gnn, "choose_keys", lambda *args: [((1,), 0.01)])
    rng = np.random.default_rng(1)
    ids = [f"v{i}" for i in rng.integers(150, size=600)]
    X = pd.DataFrame({"a": rng.normal(size=600), "id": ids})
    y = rng.integers(2, size=600)
    fresh = pd.DataFrame({"a": rng.normal(size=600), "id": rng.permutation(ids)})
    settings = {**SMALL, "n_epochs": 30, "learning_rate": 3e-3,
                "model_params": {"trunk_params": {"hidden_sizes": [32]}}}
    model = MasaClassifier(**settings).fit(X, y)
    net = network(model).train()
    net.current_batch_indices = torch.arange(600)
    with torch.no_grad():
        inside = net(*inputs(model, X)).sigmoid()[:, 0].numpy()
    outside = model.predict_proba(fresh)[:, 1]
    loss = -np.log(np.where(y == 1, inside, 1 - inside).clip(1e-6)).mean()
    assert loss > 0.6  # a leak drives this towards 0
    assert abs(inside.std() - outside.std()) < 0.1


def test_the_hidden_level_of_an_id_is_found():
    from sklearn.metrics import log_loss

    X, _, y = id_table(1500, 300)
    X_new, _, y_new = id_table(1500, 300, seed=5)
    settings = {**SMALL, "n_epochs": 25, "learning_rate": 3e-3}
    small = {"hidden_sizes": [32]}
    gnn = MasaClassifier(**settings, model_params={"trunk_params": small}).fit(X, y)
    plain = MasaClassifier(**{**settings, "model": "realmlp"}, model_params=small).fit(X, y)
    losses = [log_loss(y_new, model.predict_proba(X_new)) for model in (gnn, plain)]
    assert losses[0] < losses[1] - 0.02


def test_zero_weight_rows_send_no_message():
    X, _, y = id_table(300, 40)
    weight = np.ones(300)
    weight[200:] = 0.0
    flipped = y.copy()
    flipped[200:] = 1 - flipped[200:]
    a, b = (
        MasaClassifier(**LEARNED).fit(X, t, sample_weight=weight).predict_proba(X)
        for t in (y, flipped)
    )
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_switched_off_it_is_its_trunk():
    X, _, y = id_table()
    off = MasaClassifier(**SMALL, model_params={"n_keys": 0, "neighbor_heads": 0}).fit(X, y)
    trunk = MasaClassifier(**{**SMALL, "model": "realmlp"}).fit(X, y)
    np.testing.assert_array_equal(off.predict_proba(X), trunk.predict_proba(X))


@pytest.mark.parametrize("num_embedding", ["ple", "plr-lite"])
@pytest.mark.parametrize("columns", [["a", "b", "id"], ["id"]])
def test_numeric_embeddings_leave_the_counts_alone(num_embedding, columns):
    X, _, y = id_table()
    model = MasaClassifier(**LEARNED, num_embedding=num_embedding).fit(X[columns], y)
    assert np.isfinite(model.predict_proba(X[columns])).all()


def test_a_fitted_model_as_the_start():
    X, _, y = id_table()
    first = MasaClassifier(**LEARNED).fit(X, y)
    second = MasaClassifier(**{**LEARNED, "n_epochs": 0}).fit(X, y, init_model=first)
    np.testing.assert_allclose(second.predict_proba(X), first.predict_proba(X), atol=1e-6)


@pytest.mark.parametrize("params", [{}, {"unknown_category_zero": True}])
def test_a_category_that_was_too_rare_starts_as_the_unknown_one(tmp_path, params):
    """Its own embedding was never trained, and more rows would let the trunk read it."""
    X, _, y = id_table(800, 20)
    few = (X["id"] != "v3") | (X.groupby("id").cumcount() < 5)
    first = MasaClassifier(**SMALL, model_params=params).fit(X[few], y[few])
    first.save_model(tmp_path / "m")
    code = int(first.preprocessor_.transform(X[X["id"] == "v3"])[1][0, 0])
    before = network(first).trunk.embedding.cat_embeddings[0].weight
    for start in (first, MasaClassifier.load_model(tmp_path / "m")):
        second = MasaClassifier(**{**SMALL, "n_epochs": 0}, model_params=params)
        net = network(second.fit(X, y, init_model=start))
        after = net.trunk.embedding.cat_embeddings[0].weight
        torch.testing.assert_close(after[code], torch.zeros_like(after[0]) if params else before[0])
        others = torch.arange(len(before)) != code
        assert torch.equal(after[others], before[others])
        second.predict_proba(X)
        row = torch.zeros(1, 2), torch.tensor([[code]])
        assert net._inputs(*row, net._nodes(*row), None)[1][0, 0] == code  # the trunk reads it


@pytest.mark.parametrize("columns", [["a", "b"], ["id"]])
def test_only_numeric_or_only_categorical_columns(columns):
    X, _, y = id_table()
    assert np.isfinite(MasaClassifier(**LEARNED).fit(X[columns], y).predict_proba(X[columns])).all()


def test_unseen_and_missing_values():
    X, _, y = id_table()
    X.loc[:20, "id"] = None
    X.loc[10:30, "a"] = np.nan
    new = X.copy()
    new.loc[:50, "id"] = "never seen"
    assert np.isfinite(MasaClassifier(**LEARNED).fit(X, y).predict_proba(new)).all()


@pytest.mark.parametrize("n_ens", [1, 2])
def test_save_and_load_give_the_same_predictions(tmp_path, n_ens):
    X, _, y = id_table()
    model = MasaClassifier(**LEARNED, n_ens=n_ens).fit(X, y)
    model.save_model(tmp_path / "m")
    again = MasaClassifier.load_model(tmp_path / "m")
    np.testing.assert_allclose(again.predict_proba(X), model.predict_proba(X), atol=1e-6)


@pytest.mark.parametrize("extra", [{}, {"ema_decay": 0.9}, {"early_stopping_rounds": 2}])
def test_a_resumed_fit_equals_an_uninterrupted_one(tmp_path, extra):
    X, _, y = id_table()
    settings = {**SMALL, "n_epochs": 6, **extra}
    args = dict(eval_set=[(X[:100], y[:100])])
    whole = MasaClassifier(**settings).fit(X, y, **args)
    stop = [lambda info: info.stop() if info.epoch == 2 else None]
    MasaClassifier(**settings).fit(X, y, **args, callbacks=stop, checkpoint_dir=tmp_path)
    resumed = MasaClassifier(**settings).fit(X, y, **args, checkpoint_dir=tmp_path)
    np.testing.assert_allclose(resumed.predict_proba(X), whole.predict_proba(X), atol=1e-6)


@pytest.mark.parametrize("trunk", ["realmlp", "tabm", "resnet"])
def test_other_trunks(trunk):
    X, _, y = id_table()
    model = MasaClassifier(**SMALL, model_params={**NEAR, "trunk": trunk}).fit(X, y)
    assert model.predict_proba(X).shape == (400, 2)


def test_a_repeated_number_and_a_pair_of_columns_become_edges():
    rng = np.random.default_rng(0)
    a, b, price = (rng.integers(k, size=3000) for k in (30, 30, 40))
    level = rng.normal(size=(30, 30)) * 3
    y = level[a, b] + rng.normal(size=40)[price] + rng.normal(size=3000)
    X = pd.DataFrame({"a": a.astype(str), "b": b.astype(str), "price": price * 10.5,
                      "x": rng.normal(size=3000)})
    entries = network(MasaRegressor(**SMALL).fit(X, y)).connections()
    found = [entry["columns"] for entry in entries]
    assert ("price",) in found  # repeats and carries a level
    assert not any("x" in columns for columns in found if columns)  # never repeats
    assert ("a", "b") in found


@pytest.mark.parametrize("gap", [np.nan, 0.0])
def test_one_repeated_number_connects_nothing(gap):
    # Filled gaps, or the zeros of an amount: a single group, which the trunk can tell apart.
    rng = np.random.default_rng(0)
    amount, empty = rng.normal(size=2000), rng.random(2000) < 0.4
    X = pd.DataFrame({"amount": np.where(empty, gap, amount), "x": rng.normal(size=2000)})
    y = 3.0 * empty + rng.normal(size=2000)
    with pytest.warns(UserWarning, match="no column whose values repeat"):
        MasaRegressor(**SMALL, model_params={"neighbor_heads": 0}).fit(X, y)


def test_connections_are_named_whatever_the_order_of_the_columns():
    X, logit, _ = id_table()
    X.loc[::5, "b"] = np.nan
    for columns in (["id", "a", "b"], ["b", "id", "a"]):
        for encoding in ("embedding", "hybrid"):
            model = MasaRegressor(**SMALL, numeric_missing="indicator", cat_encoding=encoding)
            net = network(model.fit(X[columns].assign(flag=X.index % 2 == 0), logit))
            assert net.connections()[0]["columns"] == ("id",)


def keys_of(model, member=0):
    return [c["columns"] for c in network(model, member).connections() if c["columns"]]


def test_columns_can_be_forced_and_forbidden_as_keys(tmp_path):
    X, logit, _ = id_table()
    X["c"] = [f"c{i}" for i in np.random.default_rng(3).integers(25, size=400)]  # noise
    X["n"] = np.random.default_rng(4).integers(20, size=400) * 1.0
    settings = {**SMALL, "model_params": {"key_columns": None}}
    usual = MasaRegressor(**settings).fit(X, logit)
    assert keys_of(usual) == [("id",)]
    np.testing.assert_array_equal(usual.predict(X), MasaRegressor(**SMALL).fit(X, logit).predict(X))
    for wanted, n_keys, expected in [
        ({"force": ["c"]}, 16, [("c",), ("id",)]),
        ({"force": ["c", ("n", "c"), "id"]}, 1, [("c",), ("n", "c"), ("id",)]),
        ({"force": [["c", "n"]], "forbid": ["id"]}, 16, [("n", "c")]),
        ({"force": ["n"]}, 0, [("n",)]),
        ({"forbid": ["id", "a"]}, 16, []),
    ]:
        params = {"key_columns": wanted, "n_keys": n_keys}
        model = MasaRegressor(**SMALL, model_params=params).fit(X, logit)
        assert keys_of(model) == expected
        assert np.isfinite(model.predict(X)).all()
        model.save_model(tmp_path / "m")
        again = MasaRegressor.load_model(tmp_path / "m")
        np.testing.assert_allclose(again.predict(X), model.predict(X), atol=1e-6)
    # The keys belong to the network: a fit that goes on keeps them, whatever its rows say.
    other = X.assign(c=X["id"])
    assert keys_of(MasaRegressor(**settings).fit(other, logit, init_model=usual)) == [("id",)]
    both = MasaRegressor(**SMALL, n_ens=2, member_params=[
        {"model_params": {"key_columns": {"forbid": ["id"]}}}, {},
    ]).fit(X, logit)  # fmt: skip
    assert keys_of(both) == [] and keys_of(both, 1) == [("id",)]


def test_a_forbidden_column_joins_no_pair_and_a_forced_level_sets_the_shrinkage():
    rng = torch.Generator().manual_seed(0)
    x_cat = torch.randint(1, 31, (3000, 3), generator=rng)
    level = 3 * torch.randn(31, 31, generator=rng)
    y = (level[x_cat[:, 0], x_cat[:, 1]] + torch.randn(3000, generator=rng))[:, None]

    def keys(**wanted):
        params = {"transform_name": "identity", "robust": False, "key_columns": wanted}
        return gnn.find_keys(torch.empty(3000, 0), x_cat, y, None, params)["keys"]

    assert [0, 1] in [k for k, *_ in keys()]
    assert not any(1 in k for k, *_ in keys(forbid=["1"]))
    given = {tuple(k): shrinkage for k, shrinkage, _ in keys(force=[["0", "1"], "2"])}
    assert list(given)[:2] == [(0, 1), (2,)]
    assert given[0, 1] == pytest.approx(10 / 9, rel=0.3)  # the variance over that of the levels
    assert given[2,] > 20  # noise


def test_key_columns_that_cannot_be_used_are_reported():
    X, _, y = id_table()
    for wanted, words in [
        (["id"], "dict"), ({"force": "id"}, "list"), ({"allow": ["id"]}, "allow"),
        ({"force": ["ids"]}, "'ids'"), ({"forbid": ["ids"]}, "'ids'"),
        ({"force": [["id", "a", "b"]]}, "pair"), ({"force": [["id", "id"]]}, "pair"),
        ({"force": [["id", "a"]], "forbid": ["id"]}, "both"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match=words):
            MasaClassifier(**SMALL, model_params={"key_columns": wanted}).fit(X, y)
    X["few"] = X["id"].str[-1]
    with pytest.raises(ValueError, match="one-hot"):
        MasaClassifier(**SMALL, cat_encoding="onehot",
                       model_params={"key_columns": {"force": ["few"]}}).fit(X[["a", "few"]], y)


def test_one_hot_ids_are_reported():
    X, logit, _ = id_table()
    with pytest.warns(UserWarning, match="hybrid"):
        MasaRegressor(**SMALL, cat_encoding="onehot").fit(X, logit)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        MasaRegressor(**SMALL, cat_encoding="hybrid").fit(X, logit)


def test_neighborhoods_are_an_option():
    """They take several times the time and helped on some tables only."""
    X, y, _ = id_table()
    kinds = lambda **kw: [c["columns"] is None for c in network(  # noqa: E731
        MasaRegressor(**SMALL, **kw).fit(X, y)).connections()]  # fmt: skip
    assert kinds() and not any(kinds())
    assert sum(kinds(model_params=NEAR)) == 4


def test_a_key_that_was_found_starts_with_half_of_its_message():
    X, y, _ = id_table()
    model = MasaRegressor(**{**LEARNED, "learning_rate": 1e-9}).fit(X, y)
    found = network(model).connections()
    start = {bool(c["columns"]): c["weight"] for c in found}
    assert start == {True: pytest.approx(0.5), False: pytest.approx(1 / len(found))}


def test_training_that_goes_on_slowly_leaves_the_messages_alone():
    """They learn faster than the trunk, not at a rate of their own."""
    X, y, _ = id_table()
    first = MasaRegressor(**{**SMALL, "n_epochs": 5, "learning_rate": 3e-3}).fit(X, y)
    slow = {**SMALL, "n_epochs": 3, "learning_rate": 1e-7}
    again = MasaRegressor(**slow).fit(X, y, init_model=first)
    before, after = (np.array([c["weight"] for c in network(m).connections()])
                     for m in (first, again))  # fmt: skip
    assert np.abs(before - 0.5).max() > 0.02  # the first fit did move them
    np.testing.assert_allclose(after, before, rtol=1e-3)
    np.testing.assert_allclose(again.predict(X), first.predict(X), atol=0.01 * np.std(y))


@pytest.mark.parametrize("embedded", [None, ["x3", "x7"]])
def test_neighborhoods_start_where_two_numbers_interact(embedded):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3000, 10))).add_prefix("x")
    y = 2 * np.sign(np.sin(2.2 * X["x3"] + 0.4) * np.sin(2.2 * X["x7"] + 0.4)) + X["x0"]
    routing = {} if embedded is None else {"num_embedding": "pbld", "num_embedding_cols": embedded}
    model = MasaRegressor(**{**LEARNED, "learning_rate": 1e-9}, **routing).fit(X, y)
    net = network(model)
    assert ("x3", "x7") in [entry["columns"] for entry in net.connections()]
    x = torch.zeros(1, 10)
    none, moved = torch.empty(1, 0, dtype=torch.int64), []
    counts = torch.zeros(1, len(net.key_columns))
    base = net._project((torch.cat([x, counts], 1), none))
    for j in range(10):
        other = x.clone()
        other[0, j] = 1.0
        moved.append((net._project((torch.cat([other, counts], 1), none)) - base).abs().sum((1, 2)))
    moved = torch.stack(moved) > 1e-6  # (columns, heads)
    assert moved[:, 0].nonzero().flatten().tolist() == [3, 7]
    assert not all(moved[:, h].equal(moved[:, 0]) for h in range(4))  # the others still look around


def test_the_settings_of_the_embedding_may_sit_with_the_trunk():
    X, _, y = id_table()
    a = MasaClassifier(**SMALL, model_params={"cat_emb_dim": 3}).fit(X, y)
    b = MasaClassifier(**SMALL, model_params={"trunk_params": {"cat_emb_dim": 3}}).fit(X, y)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    recipe = realmlp_td_params("classification")
    settings = {**recipe, **SMALL, "model_params": {"trunk_params": recipe["model_params"]}}
    assert MasaClassifier(**settings).fit(X, y).predict_proba(X).shape == (400, 2)


def test_mistakes_are_reported():
    X, _, y = id_table()
    for params, words in [
        ({"trunk": "gnn"}, "trunk"),
        ({"trunk": "tabr"}, "trunk"),
        ({"trunk": "nope"}, "Unknown model"),
        ({"neighbor_heads": -1}, "neighbor_heads"),
        ({"n_keys": None}, "n_keys"),
        ({"trunk_params": [64, 64]}, "trunk_params"),
        ({"trunk": "ft_transformer"}, "one token per column"),
        ({"trunk": "tabr"}, "retrieves"),
    ]:
        with pytest.raises(ValueError, match=words):
            MasaClassifier(**SMALL, model_params=params).fit(X, y)
    with pytest.raises(ValueError, match="vectorized"):
        MasaClassifier(**SMALL, n_ens=2, ens_mode="vectorized").fit(X, y)


def test_the_flags_of_a_registered_trunk_count():
    from masamlp.core.device import resolve_amp
    from masamlp.models import _MODEL_REGISTRY, build_model, register_model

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
        net = build_model("gnn", {"trunk": "flagged"}, 3, [], 1, None)
        assert resolve_amp("auto", torch.device("xla"), net) == (False, None)
        Flagged.computes_loss = True
        with pytest.raises(ValueError, match="loss of its own"):
            build_model("gnn", {"trunk": "flagged"}, 3, [], 1, None)
    finally:
        del _MODEL_REGISTRY["flagged"]
    plain = build_model("gnn", {}, 3, [], 1, None)
    assert resolve_amp("auto", torch.device("xla"), plain) == (True, torch.bfloat16)


def test_the_rows_that_prediction_reads_are_the_same_in_every_version(monkeypatch):
    # A saved model draws them again; the stream of torch.randperm may change with torch.
    from masamlp.models import gnn

    monkeypatch.setattr(gnn, "_EVAL_CONTEXTS", 1)
    X = np.random.default_rng(0).normal(size=(40, 3)).astype("float32")
    model = MasaRegressor(model="gnn", model_params={"neighbor_heads": 2, "neighbor_rows": 6},
                          n_epochs=1, device="cpu", random_state=0).fit(X, X[:, 0])
    model.predict(X)
    assert model.model_.context.tolist() == [22, 20, 25, 4, 10, 15]
