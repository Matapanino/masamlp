"""model="gpt" with label_position="any": the label is one more column of the row."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor, aoarm_params, gpt_params
from masamlp.generative import field_log_likelihood, sample
from masamlp.models.gpt import TabularGPT

_SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "n_orders": 4}
_ANY = {**_SMALL, "label_position": "any"}
_KW = dict(
    model="gpt", model_params=_ANY, n_epochs=25, batch_size=128, learning_rate=3e-3,
    lr_scheduler="onecycle", grad_clip=1.0, device="cpu", amp=False, n_threads=2,
)
_SIZES, _FIELDS = (4, 3, 5, 3), (1, 2, 1)


def _net(out_dim=1, **kwargs):
    torch.manual_seed(0)
    net = TabularGPT(list(_SIZES), list(_FIELDS), out_dim, **{**_ANY, **kwargs})
    for p in net.parameters():  # away from the uniform initial distribution
        torch.nn.init.normal_(p, std=0.3)
    return net.eval()


def _every_row(sizes=_SIZES):
    return torch.tensor(list(itertools.product(*[range(1, s) for s in sizes])))


def _order(net, label_key):
    """A column order with the label first (-1), last (2) or between columns."""
    keys = torch.tensor([[0.4, 0.8, 0.1, label_key]])
    return net._slot_order(keys)


@pytest.mark.parametrize("label_key", [-1.0, 0.5, 2.0])
def test_rows_and_labels_together_sum_to_one(label_key):
    net = _net(out_dim=3)
    x = _every_row()
    with torch.no_grad():
        total = sum(
            net.log_likelihood(x, torch.full((len(x),), k), _order(net, label_key))
            .sum(1).exp().sum() for k in range(3)
        )
    assert total.item() == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize(
    "label_key,columns_before", [(-1.0, []), (0.5, [0, 3]), (2.0, [0, 1, 2, 3])]
)
def test_the_label_never_reaches_its_own_prediction(label_key, columns_before):
    net = _net()
    x, order = _every_row(), _order(net, label_key)
    with torch.no_grad():
        no, yes = (net.log_likelihood(x, torch.full((len(x),), k), order) for k in (0, 1))
    # Given the columns before it, the two labels share one distribution.
    torch.testing.assert_close(no[:, -1].exp() + yes[:, -1].exp(), torch.ones(len(x)))
    for slot in range(4):
        assert torch.equal(no[:, slot], yes[:, slot]) == (slot in columns_before)


def test_the_three_readings():
    net = _net(out_dim=3)
    net.log_prior.copy_(torch.log(torch.tensor([0.5, 0.3, 0.2])))
    x, none = _every_row()[:9], torch.empty(9, 0)
    want = {"last": 0.0, "first": 0.0}
    with torch.no_grad():
        for order in net.eval_orders:
            assert order[-1] == 4
            first = torch.cat([order[-1:], order[:-1]])
            terms = [[net.log_likelihood(x, torch.full((9,), k), o) for k in range(3)]
                     for o in (order, first)]
            want["last"] += torch.stack([t[:, -1] for t in terms[0]], 1) / 4
            want["first"] += torch.stack([t[:, :-1].sum(1) for t in terms[1]], 1) / 4
        want["first"] = want["first"] + net.log_prior
        want = {k: v.log_softmax(1) for k, v in want.items()}
        want["both"] = ((want["last"] + want["first"]) / 2).log_softmax(1)
        for read, expected in want.items():
            net.read = read
            torch.testing.assert_close(net(none, x).log_softmax(1), expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("kwargs", [
    {"label_position": "first"}, {"read": "last"}, {"read": "first"}, {"read": "both"},
    {"read": "both", "exact_numbers": True,
     "slot_centers": [[-1.0, 0.3, 2.0], None, None, [-0.5, 0.9]]},
])
def test_a_column_with_an_unseen_value_is_left_out(kwargs):
    """Nothing reads it, and the label comes right after the columns with a known value."""
    net = _net(out_dim=3, **kwargs)
    x = _every_row()[::7].clone()
    z = torch.tensor([[0.3, 0.9]]).expand(len(x), -1)
    with torch.no_grad():
        whole = net(z, x)
        x[1::3, 0] = 0
        x[2::3, 1:3] = 0
        x[2::6, 3] = 0
        got = net(z, x)
        assert torch.equal(got[::3], whole[::3])
        for i in (1, 2, 5):
            first, last = [], []
            rows, numbers, label = x[i : i + 1].expand(3, -1), z[:3], [4] * net.any_order
            for order in net.eval_orders[:, :4].tolist():
                known = [slot for slot in order if x[i, slot] > 0]
                rest = [slot for slot in order if x[i, slot] == 0]
                terms = net.log_likelihood(rows, torch.arange(3),
                                           torch.tensor([label + known + rest]), numbers)
                first.append(terms[:, :4].sum(1))
                if net.any_order:
                    row = torch.cat([rows[:1], torch.zeros(1, 1, dtype=torch.int64)], 1)
                    h = net._hidden(row, torch.zeros(1).long(), torch.tensor([known + label]),
                                    numbers[:1])
                    last.append(net.label_head(h[0, -1]).log_softmax(-1))
            want = (sum(first) / 4 + net.log_prior).log_softmax(-1)
            if net.read != "first":
                direct = sum(last) / 4
                want = direct if net.read == "last" else (direct + want) / 2
            torch.testing.assert_close(got[i].log_softmax(-1), want.log_softmax(-1), atol=1e-5,
                                       rtol=0)


def test_a_label_that_was_always_last_stays_there():
    """Such a network never saw a label after some of the columns only."""
    net = _net(out_dim=3, p_label_last=1.0, p_label_first=0.0)
    x = _every_row()[::7].clone()
    x[::2, 0] = 0
    rows, start = torch.cat([x, torch.zeros_like(x[:, :1])], 1), torch.zeros_like(x[:, 0])
    with torch.no_grad():
        want = sum(
            net.label_head(net._hidden(rows, start, order.expand(len(x), -1))[:, -1])
            .log_softmax(-1) for order in net.eval_orders
        ) / 4
        torch.testing.assert_close(net(torch.empty(len(x), 0), x), want, atol=1e-5, rtol=0)


def test_the_last_block_computes_the_label_only():
    net = _net(out_dim=3)
    x, widths = _every_row(), []
    order = net.eval_orders[:1].expand(len(x), -1)
    unknown = torch.cat([x, torch.zeros_like(x[:, :1])], 1)
    with torch.no_grad():
        states = net._hidden(unknown, torch.zeros_like(x[:, 0]), order)[:, -1]
        net.n_orders = 1
        for block in net.blocks:
            block.ff.register_forward_pre_hook(lambda _, h: widths.append(h[0].shape[1]))
        got = net.label_log_posterior(x)
    assert widths == [5, 1]
    want = net.label_head(states).log_softmax(-1)
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-6)


def test_where_the_label_stands_in_training_and_the_loss(monkeypatch):
    net = _net(p_label_last=0.6, p_label_first=0.1, gen_weight=0.3)
    x = _every_row().repeat(60, 1)
    y = torch.arange(len(x)) % 2
    seen, original = [], TabularGPT.log_likelihood

    def watch(self, x, y, order, *args):
        out = original(self, x, y, order, *args)
        seen.append((order, out))
        return out

    monkeypatch.setattr(TabularGPT, "log_likelihood", watch)
    torch.manual_seed(1)
    with torch.no_grad():
        loss = net(torch.empty(len(x), 0), x, y)
    (order, terms), = seen
    place = (order == 4).nonzero()[:, 1]
    # Anywhere: three columns leave four places, two of them at the ends.
    assert (place == 4).float().mean().item() == pytest.approx(0.6 + 0.3 / 4, abs=0.02)
    assert (place == 0).float().mean().item() == pytest.approx(0.1 + 0.3 / 4, abs=0.02)
    # The second column has two slots; the loss counts columns.
    torch.testing.assert_close(loss, -(terms[:, 4] + 0.3 * terms[:, :4].sum(1) / 3))


def test_an_unknown_label_leaves_the_columns():
    """Code 0 means unknown, as for every column: no loss of its own and nothing to read."""
    net = _net()
    x = _every_row()[:20]
    with torch.no_grad():
        terms = net.log_likelihood(x, torch.full((20,), -1), _order(net, 0.5))
    assert (terms[:, -1] == 0).all() and (terms[:, :-1] < 0).all()


def test_many_classes_do_not_widen_the_columns():
    net = _net(out_dim=300)
    assert net.head.shape == (4, max(_SIZES), 32) and net.head_bias.shape == (4, max(_SIZES))
    assert net.label_head.weight.shape == (300, 32)


_SHARES = np.array([[0.30, 0.05, 0.05], [0.02, 0.08, 0.10], [0.05, 0.25, 0.10]])


def _known(n, seed=0):
    """Rows of two columns from a joint distribution that is known: a class has a table of
    cell probabilities, so log p(y | row) can be written down."""
    joint = np.stack([0.6 * _SHARES, 0.4 * _SHARES[::-1, ::-1]])  # class, a, b
    cell = np.random.default_rng(seed).choice(18, size=n, p=joint.ravel())
    y, a, b = np.unravel_index(cell, joint.shape)
    X = pd.DataFrame({"a": np.array(["x", "y", "z"])[a], "b": b * 1.5})
    return X, y, (joint / joint.sum(0))[1, a, b]


def _error(model, X, truth):
    """Mean distance from the true posterior; 0.23 for a model that learned the prior only."""
    return np.abs(model.predict_proba(X)[:, 1] - truth).mean()


@pytest.fixture(scope="module")
def known():
    X, y, _ = _known(3000)
    return X, y, MasaClassifier(**{**_KW, "n_epochs": 50}).fit(X, y)


@pytest.mark.parametrize("read", ["last", "first", "both"])
def test_every_reading_finds_the_true_posterior(known, read, monkeypatch):
    grid, _, truth = _known(200, seed=1)
    monkeypatch.setattr(known[2].model_, "read", read)
    assert _error(known[2], grid, truth) < 0.05


def test_weights_members_classes_and_files(tmp_path):
    X, y, _ = _known(400)
    y = np.array(["no", "yes", "maybe"])[np.where(X["b"] == 3.0, 2, y)]
    kw = {**_KW, "n_ens": 2}
    model = MasaClassifier(**kw, eval_metric="multi_logloss").fit(X, y, eval_set=[(X, y)])
    p = model.predict_proba(X)
    assert p.shape == (400, 3) and model.score(X, y) > 0.7
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(model.predict_proba_members(X).mean(1), p, atol=1e-6)
    model.save_model(str(tmp_path / "m"))
    np.testing.assert_allclose(
        MasaClassifier.load_model(str(tmp_path / "m")).predict_proba(X), p, atol=1e-6
    )


@pytest.mark.parametrize("est", [MasaClassifier, MasaRegressor])
def test_rows_without_weight_leave_the_start_alone(est):
    X, y, _ = _known(400)
    y[y == 1] = 2
    y[:3] = 1  # a class without weight
    if est is MasaRegressor:
        y = y + np.random.default_rng(0).random(400)
    weight = np.r_[0.0, 0.0, 0.0, np.random.default_rng(0).random(397) + 0.5]
    start = est(**{**_KW, "n_epochs": 0}).fit(X, y, weight)
    longer = est(**{**_KW, "n_epochs": 0}).fit(
        pd.concat([X, X, X], ignore_index=True), np.r_[y, y, y], np.r_[weight, np.zeros(800)]
    )
    state = start.model_.state_dict()
    torch.testing.assert_close(longer.model_.state_dict(), state, rtol=0, atol=1e-6)


def test_weights_move_the_direct_reading():
    X, y, truth = _known(1500)
    model = MasaClassifier(**_KW, class_weight={0: 1.0, 1: 5.0}).fit(X, y)
    odds = truth / (1 - truth) * 5
    assert _error(model, X, odds / (1 + odds)) < 0.05 < _error(model, X, truth)


def test_sampling_and_evidence_still_work(known, monkeypatch):
    X, _, model = known
    monkeypatch.setattr(model.model_, "read", "first")
    rows = sample(model, 2000, label=1, random_state=0)
    assert list(rows.columns) == ["a", "b"]
    share = rows.groupby(["a", "b"]).size().unstack().to_numpy() / 2000
    assert np.abs(share - _SHARES[::-1, ::-1] / _SHARES.sum()).max() < 0.05
    assert len(sample(model, 0)) == 0
    scores = field_log_likelihood(model, X.iloc[:20])
    assert scores.shape == (20, 2, 2)
    prior = model.model_.log_prior
    logit = scores.sum(1) @ [-1, 1] + (prior[1] - prior[0]).item()
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)), model.predict_proba(X.iloc[:20])[:, 1],
                               atol=1e-5)


def test_the_label_alone():
    """gen_weight=0 with the label last is a plain classifier: the columns' heads stay put."""
    X, y, truth = _known(1500)
    params = {**_ANY, "gen_weight": 0.0, "p_label_last": 1.0, "p_label_first": 0.0}
    start = MasaClassifier(**{**_KW, "model_params": params, "n_epochs": 0}).fit(X, y).model_
    # From some starts, the loss of the label alone stays at the prior for many updates.
    kw = {**_KW, "model_params": params, "n_epochs": 50, "random_state": 0}
    model = MasaClassifier(**kw).fit(X, y)
    assert _error(model, X, truth) < 0.05
    torch.testing.assert_close(model.model_.head_bias, start.head_bias)
    assert not torch.equal(model.model_.label_head.bias, start.label_head.bias)


@pytest.mark.parametrize("wrong,match", [
    ({"label_position": "last"}, "label_position"),
    ({"read": "middle"}, "read"),
    ({"p_label_last": 0.9, "p_label_first": 0.2}, "p_label_last"),
    ({"gen_weight": -1.0}, "gen_weight"),
    ({"label_position": "first", "read": "both"}, "'last' and 'both' need label_position='any'"),
    # What was never trained cannot be read.
    ({"read": "first", "p_label_last": 1.0, "p_label_first": 0.0}, "read='first'.*p_label_last"),
    ({"read": "both", "p_label_last": 1.0, "p_label_first": 0.0}, "read='both'.*p_label_last"),
    ({"read": "first", "gen_weight": 0.0}, "read='first'.*gen_weight"),
    ({"p_label_last": 0.0, "p_label_first": 1.0}, "read='last'.*p_label_first"),
    ({"read": "both", "p_label_last": 0.0, "p_label_first": 1.0}, "read='both'.*p_label_first"),
])
def test_wrong_settings(wrong, match):
    X, y, _ = _known(50)
    with pytest.raises(ValueError, match=match):
        MasaClassifier(**{**_KW, "model_params": {**_ANY, **wrong}}).fit(X, y)


@pytest.mark.parametrize("change", [
    {"gen_weight": 0.0}, {"p_label_last": 1.0, "p_label_first": 0.0},
])
def test_columns_that_never_followed_the_label(change):
    X, y, _ = _known(100)
    members = [{}, {"model_params": change}]
    model = MasaClassifier(**{**_KW, "n_epochs": 1}, n_ens=2, member_params=members).fit(X, y)
    assert model.predict_proba(X).shape == (100, 2)
    for ask in (lambda: sample(model, 5, label=1), lambda: sample(model, 5),
                lambda: sample(model, 5, given=X[:5]), lambda: field_log_likelihood(model, X)):
        with pytest.raises(ValueError, match="p_label_last < 1 and gen_weight > 0"):
            ask()


@pytest.mark.parametrize("change", [
    {"read": "last", "gen_weight": 0.0},
    {"read": "first", "p_label_last": 0.0, "p_label_first": 1.0},
    {"read": "both", "p_label_last": 0.0, "p_label_first": 0.99},
])
def test_a_reading_needs_only_its_own_training(change):
    X, y, _ = _known(50)
    params = {**_ANY, **change}
    model = MasaClassifier(**{**_KW, "n_epochs": 1, "model_params": params}).fit(X, y)
    assert model.predict_proba(X).shape == (50, 2)


def test_init_model():
    X, y, _ = _known(300)
    kw = {**_KW, "n_epochs": 1}
    first = MasaClassifier(**kw).fit(X, y)
    other = {**_ANY, "gen_weight": 0.2, "p_label_last": 0.9, "p_label_first": 0.0, "read": "both"}
    still = MasaClassifier(**{**kw, "n_epochs": 0, "model_params": other})
    still.fit(X, y, init_model=first)
    torch.testing.assert_close(still.model_.state_dict(), first.model_.state_dict())
    with pytest.raises(ValueError, match="label_position"):
        MasaClassifier(**{**kw, "model_params": _SMALL}).fit(X, y, init_model=first)


def test_preset():
    for n, updates in ((300, 600), (3000, 1000), (10_000, 1500), (100_000, 3900)):
        params = aoarm_params(n)
        assert params["n_epochs"] * np.ceil(n / params["batch_size"]) >= updates
        assert params["model_params"]["label_position"] == "any"
        assert params["model_params"]["exact_numbers"] is True
    width = [aoarm_params(n)["model_params"]["d_model"] for n in (300, 10_000, 100_000, 10**6)]
    assert width == sorted(width) and width[0] < width[-1]
    large, plain = aoarm_params(200_000), gpt_params()
    assert {**large["model_params"], **plain["model_params"]} == large["model_params"]
    assert {**large, "model_params": plain["model_params"]} == plain
    X, y, _ = _known(200)
    for est, target in ((MasaClassifier, y), (MasaRegressor, y + X["b"])):
        params = {**aoarm_params(200), "n_epochs": 2}
        assert est(**params, device="cpu").fit(X, target).predict(X).shape == (200,)
