"""``model="gnn"`` against plain loops, and the cases an independent review broke."""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
from masamlp.core.trainer import _build_param_groups
from masamlp.models import build_model, gnn

SMALL = {"model": "gnn", "n_epochs": 2, "batch_size": 64, "device": "cpu", "random_state": 0}
LEARNED = {**SMALL, "model_params": {"neighbor_heads": 4}}


def network(transform="sigmoid", n=60, targets=1, trunk="realmlp", **params):
    """An untrained network with three keys (an id, a repeated number, their pair) and four
    neighborhoods."""
    params = {"neighbor_heads": 4, **params}
    rng = torch.Generator().manual_seed(1)
    x_num = torch.randn(n, 2, generator=rng)
    x_num[:, 1] = torch.randint(6, (n,), generator=rng).float()
    x_cat = torch.randint(1, 9, (n, 1), generator=rng)
    y = {
        "sigmoid": lambda: torch.randint(2, (n,), generator=rng),
        "softmax": lambda: torch.randint(targets, (n,), generator=rng),
        "exp": lambda: torch.randint(9, (n, targets), generator=rng).float(),
        "identity": lambda: torch.randn(n, targets, generator=rng),
    }[transform]()
    torch.manual_seed(0)
    classes = {"sigmoid": 2, "softmax": targets}.get(transform)
    own = {"n_label_classes": classes, "transform_name": transform, "trunk": trunk, **params}
    keys = [[[2], 0.7, [None]], [[1], 2.0, [None]], [[1, 2], 1.3, [None, None]]]
    found = {"keys": keys, "shrinkage": 3.0}
    net = build_model("gnn", {"id_min_count": 3, "found_keys": found, **own}, 2, [9], targets)
    net.data_init(x_num, x_cat)
    with torch.no_grad():
        net.output_layer.weight.normal_(std=0.5)
        net.message_weight.normal_()
    net.set_candidates(x_num, x_cat, y, torch.rand(n, generator=rng) + 0.1)
    net._read_corpus()
    return net


def by_hand(net, x_num, x_cat, own=None):
    """The message to one row, one pair of rows at a time, in fp64."""
    n, weight = len(net.cand_y), net.cand_w.double()
    net.trunk.eval()
    with torch.no_grad():
        everyone = net._corpus_inputs(torch.arange(n))
        raw = net.trunk(*everyone).double()
        near = net._project(everyone).double()
        nodes = net._nodes(x_num, x_cat)
        rows = None if own is None else torch.tensor([own])
        mine = net._project(net._inputs(x_num, x_cat, nodes, rows)).double()[:, 0]
    raw = raw[:, None] if raw.ndim == 2 else raw
    name = net.transform_name
    if name == "sigmoid":
        p = 1 / (1 + torch.exp(-raw))
        target, slope = net.cand_y.double()[:, None], p * (1 - p)
    elif name == "softmax":
        p = torch.exp(raw) / torch.exp(raw).sum(-1, keepdim=True)
        target, slope = torch.eye(net.out_dim).double()[net.cand_y], p * (1 - p)
    elif name == "exp":
        p = torch.exp(raw)
        target, slope = net.cand_y.double(), p
    else:
        p = raw
        target, slope = net.cand_y.double(), torch.ones_like(raw)
    r, h = target - p.mean(1) / 2, slope.mean(1)
    h = (h + (weight[:, None] * h).sum(0) / weight.sum()) / 2
    r = r - (weight[:, None] * r).sum(0) / weight.sum()

    def same(j, columns):
        def value(a, b, c):
            return a[0, c] if c < 2 else b[0, c - 2]

        other = net.cand_x_num[[j]], net.cand_x_cat[[j]]
        return all(value(x_num, x_cat, c) == value(*other, c) for c in columns)

    total = torch.zeros(net.out_dim, dtype=torch.float64)
    kinds = [(k, lambda j, c=c: float(same(j, c))) for k, c in enumerate([(2,), (1,), (1, 2)])]
    kinds += [
        (3 + k, lambda j, k=k: math.exp(-0.5 * float(((mine[k] - near[k, j]) ** 2).sum())))
        for k in range(net.neighbor_heads)
    ]
    for k, kernel in kinds:
        above = torch.zeros_like(total)
        below = torch.zeros_like(total)
        for j in range(n):
            if j != own:
                above += kernel(j) * weight[j] * r[j]
                below += kernel(j) * weight[j] * h[j]
        level = above / (below + math.exp(net.message_shrinkage[k]))
        if name == "exp":
            level = torch.log1p(level.clamp_min(-0.999))
        total += math.log1p(math.exp(net.message_weight[k])) * level
    return total


@pytest.mark.parametrize(
    ("transform", "targets", "trunk"),
    [("sigmoid", 1, "realmlp"), ("softmax", 3, "realmlp"), ("exp", 2, "realmlp"),
     ("identity", 2, "realmlp"), ("sigmoid", 1, "tabm")],
)  # fmt: skip
def test_messages_equal_a_plain_loop(transform, targets, trunk):
    net = network(transform, targets=targets, trunk=trunk)
    net.train()  # dropout must not reach the tables
    net.current_batch_indices = torch.arange(60)
    tables = net._tables()
    for row in (0, 17, 59):
        x_num, x_cat = net.cand_x_num[[row]], net.cand_x_cat[[row]]
        nodes = net.nodes[[row]].long()
        inputs = net._inputs(x_num, x_cat, nodes, torch.tensor([row]))
        inside = net._messages(inputs, nodes, torch.tensor([row]), tables).detach()[0]
        torch.testing.assert_close(inside.double(), by_hand(net, x_num, x_cat, row), atol=2e-4,
                                   rtol=2e-4)  # fmt: skip
    net.eval()
    x_num, x_cat = torch.tensor([[0.3, 2.0]]), torch.tensor([[4]])
    nodes = net._nodes(x_num, x_cat)
    with torch.no_grad():
        new = net._messages(net._inputs(x_num, x_cat, nodes, None), nodes, None, net._tables())
    torch.testing.assert_close(new[0].double(), by_hand(net, x_num, x_cat), atol=2e-4, rtol=2e-4)


def test_values_without_peers_have_no_node():
    net = network()
    x_num = torch.tensor([[0.0, 2.0], [0.0, 2.5], [0.0, 2.0], [0.0, 99.0]])
    x_cat = torch.tensor([[4], [4], [0], [8]])
    known = net._nodes(x_num, x_cat) < net.n_nodes
    seen_pair = bool(((net.cand_x_num[:, 1] == 2) & (net.cand_x_cat[:, 0] == 4)).any())
    assert known.tolist() == [
        [True, True, seen_pair], [True, False, False], [False, True, False], [True, False, False],
    ]  # fmt: skip


def test_two_pairs_never_share_a_node():
    x_num = torch.arange(300.0).repeat_interleave(300)[:, None]
    x_cat = torch.arange(1, 301).repeat(300)[:, None]
    key = gnn._Key((0, 1), x_num[:60000], x_cat[:60000], [None, None])
    assert key.n_values == 60000 and len(key(x_num[:60000], x_cat[:60000]).unique()) == 60000


def test_prediction_from_more_rows_keeps_the_scale():
    """The kernel sums over 480 rows are scaled down to those over 60."""
    net = network(neighbor_heads=2, neighbor_rows=60)
    big = copy.deepcopy(net)
    big.set_candidates(
        net.cand_x_num.repeat(8, 1), net.cand_x_cat.repeat(8, 1), net.cand_y.repeat(8),
        net.cand_w.repeat(8),
    )  # fmt: skip
    big._read_corpus()
    z = net._project(net._corpus_inputs(torch.arange(5)))
    r, h = torch.randn(60, 1), torch.rand(60, 1)
    small_sums = net._sum_near(z, None, net._sum_messages(r, h))
    tables = big._sum_messages(r.repeat(8, 1), h.repeat(8, 1))
    # The same projections: eight copies change the counts the trunk reads.
    tables["z"] = net._project(net._corpus_inputs(torch.arange(60))).repeat(1, 8, 1)
    tables = {k: v[torch.arange(480) % 480] if k in "rh" else v for k, v in tables.items()}
    big.context = torch.arange(480)
    for a, b in zip(small_sums, big._sum_near(z, None, tables), strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_noise_columns_do_not_become_keys():
    rng = torch.Generator().manual_seed(0)
    x_cat = torch.randint(1, 151, (2000, 120), generator=rng)
    y = torch.randn(2000, 1, generator=rng)
    none = torch.empty(2000, 0)
    assert len(gnn.choose_keys(none, x_cat, y, 16, False)) <= 1
    y += torch.randn(151, 1, generator=rng)[x_cat[:, 7]]
    assert gnn.choose_keys(none, x_cat, y, 16, False)[0][0] == (7,)


def test_selection_on_a_part_of_a_large_table():
    rng = torch.Generator().manual_seed(0)
    x_cat = torch.randint(1, 1001, (250_000, 2), generator=rng)
    y = torch.randn(250_000, 1, generator=rng) + torch.randn(1001, 1, generator=rng)[x_cat[:, 1]]
    assert gnn.choose_keys(torch.empty(250_000, 0), x_cat, y, 4, True)[0][0] == (1,)


def ids(n, n_ids, seed=0):
    rng = np.random.default_rng(seed)
    codes = np.arange(n) % n_ids
    X = pd.DataFrame({"x": rng.normal(size=n), "id": [f"v{i}" for i in codes]})
    return X, np.random.default_rng(9).normal(size=n_ids)[codes], rng


def test_an_id_reads_the_same_in_training_and_prediction():
    """20 rows per id: a training row has 19 others, a new row 20."""
    X, level, rng = ids(400, 20)
    model = MasaClassifier(**SMALL).fit(X, (level + rng.logistic(size=400) > 0).astype(int))
    net = model.models_[0]
    x_num, x_cat = (torch.from_numpy(a) for a in model.preprocessor_.transform(X))
    nodes = net._nodes(x_num, x_cat)
    for rows in (torch.arange(400), None):
        assert (net._inputs(x_num, x_cat, nodes, rows)[1] == 0).all()


def test_the_unit_of_the_sample_weights_does_not_matter():
    X, level, rng = ids(400, 40)
    y, w = (level + rng.logistic(size=400) > 0).astype(int), rng.uniform(0.5, 2, size=400)
    a, b = (
        MasaClassifier(**LEARNED).fit(X, y, sample_weight=w * unit).predict_proba(X)
        for unit in (1.0, 1e-3)
    )
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_strong_levels_of_a_count_target_do_not_explode():
    X, level, rng = ids(1500, 150)
    y = rng.poisson(np.exp(2 * level - 1))
    settings = {**SMALL, "n_epochs": 15, "learning_rate": 3e-3}
    model = MasaRegressor(**settings, objective="poisson", model_params={"neighbor_heads": 0})
    assert model.fit(X, y).predict(X).max() < 3 * y.max()


def test_outliers_do_not_hide_a_level_from_a_robust_loss():
    X, level, rng = ids(1500, 150)
    y = level + 0.3 * rng.normal(size=1500)
    y[::100] += 200.0
    settings = {**SMALL, "n_epochs": 25, "learning_rate": 3e-3}
    model = MasaRegressor(**settings, objective="mae", model_params={"neighbor_heads": 0})
    assert np.corrcoef(model.fit(X, y).predict(X), level)[0, 1] > 0.8


@pytest.mark.parametrize(
    ("lr", "factors", "expected"),
    [(1e-4, None, 3e-3), (1e-3, None, 0.03), (0.04, None, 0.03), (0.2, None, 0.03),
     (0.2, {"message_*": {"lr_factor": 0.1}}, 3e-3)],
)  # fmt: skip
def test_the_messages_learn_fast_but_not_at_any_rate(lr, factors, expected):
    """30 times the rate of a preset that trains its trunk at 0.2 made fits diverge."""
    net = network()
    groups = _build_param_groups(net, [], lr, param_factors=factors)
    rates = {id(p): (g["lr"], g["lr_factor"]) for g in groups for p in g["params"]}
    for p in (net.message_weight, net.message_shrinkage):
        rate, factor = rates[id(p)]
        assert rate == pytest.approx(expected) and factor == pytest.approx(expected / lr)
    assert rates[id(net.near.weight)][0] == pytest.approx(lr)


@pytest.mark.parametrize("log_shrinkage", [-200.0, 200.0])
def test_an_extreme_shrinkage_keeps_the_gradients_finite(log_shrinkage):
    """Its logarithm learns fast: some steps in one direction must not be enough for
    infinity over infinity."""
    net = network("identity").train()
    with torch.no_grad():
        net.message_shrinkage.fill_(log_shrinkage)
    rows = torch.arange(20)
    net.current_batch_indices = rows
    net(net.cand_x_num[rows], net.cand_x_cat[rows]).square().sum().backward()
    for name, p in net.named_parameters():
        assert p.grad is None or p.grad.isfinite().all(), name
    if log_shrinkage < 0:  # and it finds the way back
        assert (net.message_shrinkage.grad != 0).any()


@pytest.mark.parametrize("mean", [1e-6, 1e9])
def test_the_shrinkage_starts_inside_its_range(mean):
    """Under a log link it is measured in the mean of the target."""
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 2)), mean * rng.uniform(0.5, 1.5, size=200)
    est = MasaRegressor(**{**SMALL, "n_epochs": 1, "objective": "poisson"}, learning_rate=1e-9)
    shrinkage = [message["shrinkage"] for message in est.fit(x, y).model_.connections()]
    np.testing.assert_allclose(shrinkage, 10.0 * y.mean(), rtol=1e-3)


def test_no_row_with_weight_is_an_error():
    net = network()
    with pytest.raises(ValueError, match="weight"):
        net.set_candidates(net.cand_x_num, net.cand_x_cat, net.cand_y, torch.zeros(60))


@pytest.mark.parametrize("copies", [False, True])
@pytest.mark.parametrize("neighbor_rows", [5, 1024])  # drawn or all
def test_rows_without_weight_count_nowhere(monkeypatch, copies, neighbor_rows):
    """A corpus that holds them and one that does not give the same answers."""
    monkeypatch.setattr(gnn, "_MAX_LEVELS", 4)  # the pair cuts its number into bins
    net = network(neighbor_rows=neighbor_rows, id_min_count=5)
    net.copies = copies
    x_num, x_cat, y, weight = (net.cand_x_num, net.cand_x_cat, net.cand_y, net.cand_w)
    x_num[50:], x_cat[50:] = x_num[:10], x_cat[:10]  # equal rows
    weight[::3] = 0.0
    x_num[:30:3, 1], x_cat[:30:3] = 99.0, 5  # a value of their own, and a common one
    used = weight.nonzero().flatten()
    part = copy.deepcopy(net)
    net.set_candidates(x_num, x_cat, y, weight)
    part.set_candidates(x_num[used], x_cat[used], y[used], weight[used])
    new = torch.tensor([[0.3, 2.0], [0.1, 99.0], [0.2, 5.0]]), torch.tensor([[5], [5], [1]])
    with torch.no_grad():
        torch.testing.assert_close(net.eval()(*new), part.eval()(*new))
        assert (weight[net.context] > 0).all()
        out = []
        for member, rows in ((net.train(), used), (part.train(), torch.arange(len(used)))):
            member.current_batch_indices = rows
            torch.manual_seed(0)
            out.append(member(member.cand_x_num[rows], member.cand_x_cat[rows]))
        torch.testing.assert_close(*out)
        net.current_batch_indices = torch.arange(60)
        assert torch.isfinite(net(x_num, x_cat)).all()


def test_a_new_corpus_brings_its_own_weights():
    net = network()
    net.set_candidates(net.cand_x_num, net.cand_x_cat, net.cand_y)
    torch.testing.assert_close(net.cand_w, torch.ones(60))


def test_gradients_of_a_prediction():
    X, level, rng = ids(400, 40)
    model = MasaClassifier(**SMALL).fit(X, (level + rng.logistic(size=400) > 0).astype(int))
    model.predict_proba(X)
    x_num, x_cat = (torch.from_numpy(a) for a in model.preprocessor_.transform(X))
    for _ in range(2):
        x = x_num.clone().requires_grad_()
        model.models_[0](x, x_cat).sum().backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_members_share_the_search_for_keys(monkeypatch):
    X, level, rng = ids(400, 40)
    calls, choose = [], gnn.choose_keys
    monkeypatch.setattr(gnn, "choose_keys", lambda *a: calls.append(1) or choose(*a))
    y = (level * 3 + rng.logistic(size=400) > 0).astype(int)
    model = MasaClassifier(**LEARNED, n_ens=3).fit(X, y)
    assert len(calls) == 1
    assert all(net.connections()[0]["columns"] == ("id",) for net in model.models_)


def test_a_table_without_keys_trains_the_plain_trunk():
    """No unused inputs: they would change the first layer's scale."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4))).add_prefix("x")
    y = X["x0"] + rng.normal(size=300)
    plain = MasaRegressor(**{**SMALL, "model": "realmlp"}).fit(X, y)
    with pytest.warns(UserWarning, match="alone"):
        graph = MasaRegressor(**SMALL, model_params={"neighbor_heads": 0}).fit(X, y)
    np.testing.assert_array_equal(plain.predict(X), graph.predict(X))


def test_a_missing_category_joins_no_group():
    x_cat = torch.tensor([[1], [0], [0], [1]])
    key = gnn._Key((0,), torch.empty(4, 0), x_cat, [None])
    assert key(torch.empty(4, 0), x_cat).tolist() == [0, key.n_values, key.n_values, 0]


def test_a_pair_of_noise_columns_is_no_key():
    found = 0
    for seed in range(6):
        rng = torch.Generator().manual_seed(seed)
        x_cat = torch.randint(1, 13, (1500, 8), generator=rng)  # below 16 values alone
        r = torch.randn(1500, 1, generator=rng)
        found += len(gnn.choose_keys(torch.empty(1500, 0), x_cat, r, 16, True))
    assert found == 0


def test_outliers_do_not_hide_a_column_from_a_robust_loss():
    X, level, rng = ids(1500, 150)
    y = level + 0.3 * rng.normal(size=1500)
    y[rng.permutation(1500)[:30]] += 1000.0
    x_cat = torch.from_numpy(X["id"].str[1:].astype(int).to_numpy() + 1)[:, None]
    args = torch.empty(1500, 0), x_cat, torch.from_numpy(y)[:, None], None
    params = {"transform_name": "identity", "robust": True}
    assert gnn.find_keys(*args, params)["keys"][0][0] == [0]
    assert not gnn.find_keys(*args, {**params, "robust": False})["keys"]
    noise = rng.permutation(y)  # the outliers shift the mean, which is no level of a group
    assert not gnn.find_keys(*args[:2], torch.from_numpy(noise)[:, None], None, params)["keys"]


def test_a_schedule_free_optimizer_starts_every_epoch_with_current_tables(monkeypatch):
    """It evaluates with averaged weights and swaps the others back in."""
    pytest.importorskip("schedulefree")
    X, level, rng = ids(400, 40)
    differences, forward, train = [], gnn.TabularGNN.forward, gnn.TabularGNN.train

    def epoch_begins(self, mode=True):
        self.first = mode
        return train(self, mode)

    def compare(self, x_num, x_cat):
        out = forward(self, x_num, x_cat)
        if self.training and self.first:
            used, self._eval_cache = self._eval_cache, None
            differences.append(float((used["r"] - self._tables()["r"]).abs().max()))
            self._eval_cache, self.first = used, False
        return out

    monkeypatch.setattr(gnn.TabularGNN, "train", epoch_begins)
    monkeypatch.setattr(gnn.TabularGNN, "forward", compare)
    settings = {**SMALL, "n_epochs": 4, "learning_rate": 0.01, "optimizer": "schedulefree_adamw"}
    model = MasaRegressor(**settings, model_params={"trunk_params": {"dropout": 0.0}})
    model.fit(X, level, eval_set=[(X, level)])
    assert len(differences) == 4 and max(differences) < 1e-6


def plain_kernel_sums(z, other, values, mine=None, theirs=None):
    """The formula itself, for autograd to differentiate."""
    kernel = torch.exp(-0.5 * (z[:, :, None] - other[:, None]).square().sum(-1))
    if mine is not None:
        kernel = kernel * (mine[:, None] != theirs)
    return kernel @ values


@pytest.mark.parametrize("batch", [None, "rows", "copies"])
@pytest.mark.parametrize("sums", [gnn._block_sums, gnn._kernel_sums])
def test_kernel_sums_and_their_gradients(monkeypatch, sums, batch):
    """On a CPU (in blocks, with a backward of its own) and on a device."""
    monkeypatch.setattr(gnn, "_BLOCK", 3 * 40 * 32)  # 4 blocks, the last one smaller
    rng = torch.Generator().manual_seed(0)
    z, other = (torch.randn(3, n, 2, dtype=torch.float64, generator=rng) for n in (40, 100))
    values = torch.randn(100, 4, dtype=torch.float64, generator=rng)
    mine = theirs = None
    if batch:  # 13 numbers: each names several rows on both sides
        mine = torch.randperm(200, generator=rng)[:40] if batch == "rows" else torch.arange(40) % 13
        theirs = torch.randint(200, (100,), generator=rng)
        assert (mine[:, None] == theirs).any()
    results = []
    for f in (sums, plain_kernel_sums):
        leaves = [x.clone().requires_grad_() for x in (z, other)]
        out = f(*leaves, values, mine, theirs)
        (out * torch.linspace(-1, 1, out.numel(), dtype=out.dtype).view_as(out)).sum().backward()
        results.append([out.detach(), *(x.grad for x in leaves)])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
    with torch.inference_mode():
        torch.testing.assert_close(sums(z, other, values, mine, theirs), results[1][0])


def test_the_backward_of_the_kernel_sums(monkeypatch):
    monkeypatch.setattr(gnn, "_BLOCK", 0)  # 32 rows a block
    rng = torch.Generator().manual_seed(0)
    z, other = (
        torch.randn(2, n, 3, dtype=torch.float64, generator=rng).requires_grad_() for n in (5, 40)
    )
    values = torch.randn(40, 2, dtype=torch.float64, generator=rng)
    mine, theirs = torch.arange(5) % 4, torch.arange(40) % 7
    assert torch.autograd.gradcheck(
        lambda z, other: gnn._block_sums(z, other, values, mine, theirs), (z, other)
    )


@pytest.mark.parametrize("sums", ["_block_sums", "_kernel_sums"])
def test_a_column_far_from_zero_does_not_blur_the_neighborhoods(monkeypatch, sums):
    """Years, for example: the squares of 800 leave fp32 no digits for a distance of 0.5."""
    monkeypatch.setattr(gnn, "_block_sums", getattr(gnn, sums))  # both, on a CPU
    monkeypatch.setattr(gnn, "_BLOCK", 2 * 40 * 32)
    rng = torch.Generator().manual_seed(0)
    far = torch.tensor([[[800.0, -500.0]], [[-900.0, 300.0]]])
    z, other = (torch.randn(2, n, 2, generator=rng) + far for n in (40, 100))
    values = torch.randn(100, 3, generator=rng)
    mine, theirs = torch.arange(40), torch.randint(50, (100,), generator=rng)
    results = []
    for f, dtype in ((gnn._near_sums, torch.float32), (plain_kernel_sums, torch.float64)):
        leaves = [x.to(dtype, copy=True).requires_grad_() for x in (z, other)]
        out = f(*leaves, values.to(dtype), mine, theirs)
        (out * torch.linspace(-1, 1, out.numel(), dtype=dtype).view_as(out)).sum().backward()
        results.append([x.float() for x in (out.detach(), *(x.grad for x in leaves))])
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4)
    if sums == "_block_sums":
        leaves = [x[:, :12].double().requires_grad_() for x in (z, other)]
        given = values[:12].double(), mine[:12], theirs[:12]
        assert torch.autograd.gradcheck(lambda *x: gnn._near_sums(*x, *given), leaves)


def test_a_kernel_sum_never_sees_the_own_value():
    """Set to zero, not subtracted: a value of 1e12 would leave its rounding behind."""
    z = torch.randn(1, 6, 2)
    values = torch.ones(6, 1)
    values[2] = 1e12
    own = torch.arange(6)
    for sums in (gnn._block_sums, gnn._kernel_sums):
        assert sums(z, z, values, own, own)[0, 2] <= 5.0


def test_pairs_of_equal_rows():
    mine, theirs = torch.tensor([4, 1, 4, 0, 9]), torch.tensor([1, 4, 7, 4, 1, 0, 0])
    row, column = gnn._equal_pairs(mine, theirs)
    assert column.tolist() == sorted(column.tolist())
    expected = (mine[:, None] == theirs).nonzero().tolist()
    assert sorted(zip(row.tolist(), column.tolist(), strict=True)) == [tuple(e) for e in expected]
    assert len(gnn._equal_pairs(mine, theirs + 10)[0]) == 0


def test_kernel_sums_of_no_rows_and_under_autocast():
    z, other = torch.randn(2, 5, 3, requires_grad=True), torch.randn(2, 20, 3)
    values = torch.ones(20, 1)
    assert gnn._block_sums(z[:, :0], other, values, None, None).shape == (2, 0, 1)
    grads = []
    for enabled in (False, True):
        sums = gnn._block_sums(z, other, values, None, None).square().sum()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
            grads.append(torch.autograd.grad(sums, z)[0])
    torch.testing.assert_close(*grads)


@pytest.mark.parametrize("trunk", ["realmlp", "tabm"])
@pytest.mark.parametrize("training", [True, False])
def test_the_embedding_of_a_batch_is_computed_once(monkeypatch, trunk, training):
    net = network(trunk=trunk).train(training)
    rows = torch.arange(20)
    net.current_batch_indices = rows if training else None
    x = net.cand_x_num[rows], net.cand_x_cat[rows]
    calls, project = [], gnn.TabularGNN._project
    hooks = net.trunk.embedding._forward_hooks
    net.trunk.embedding.register_forward_hook(lambda module, args, out: calls.append(len(out)))

    def results(**autocast):
        net._tables()
        calls.clear()
        torch.manual_seed(3)  # the rows drawn for the neighborhoods
        with torch.autocast("cpu", dtype=torch.bfloat16, **autocast):
            out = net(*x)
        return out.detach(), *torch.autograd.grad(out.sum(), list(net.parameters()))

    shared = results(enabled=False)
    assert sorted(calls) == [20, 60]  # the batch and the rows it looks at
    results(enabled=True)
    assert sorted(calls) == [20, 20, 60]  # the neighborhoods read fp32
    monkeypatch.setattr(gnn.TabularGNN, "_project",
                        lambda self, inputs, embedded=None: project(self, inputs))
    for a, b in zip(shared, results(enabled=False), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert len(hooks) == 1  # the one of this test
