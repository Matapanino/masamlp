"""Tokens and column orders of model="gpt" at their edges, and sampling."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.models.gpt import TabularGPT


def _every_code(tok):
    """Every combination of the first column's slot values, possible or not."""
    sizes = [len(observed) for observed in tok.columns_[0]["parts"]]
    return np.stack(np.meshgrid(*[np.arange(1, n + 1) for n in sizes]), -1).reshape(-1, len(sizes))


def test_a_boolean_column_read_as_a_number_comes_back():
    flag = np.arange(200) % 3 == 0
    frame = pd.DataFrame({"flag": flag})
    tok = FieldTokenizer(categorical_features=None).fit(frame)
    back = tok.decode(tok.transform(frame)[1], np.random.default_rng(0))["flag"]
    assert back.dtype == bool
    np.testing.assert_array_equal(back, flag)


@pytest.mark.parametrize("values", [
    np.arange(1001), np.arange(-1234, 40), np.round(np.arange(-3.7, 99.95, 0.1), 1),
])
def test_combined_digits_stay_inside_the_fitted_range(values):
    tok = FieldTokenizer().fit(pd.DataFrame({"v": np.repeat(values, 3)}))
    assert tok.columns_[0]["kind"] == "digits"
    back = tok.decode(_every_code(tok), np.random.default_rng(0))["v"]
    assert back.min() == values.min() and back.max() == values.max()
    assert set(values) <= set(back)


@pytest.mark.parametrize("n_keys, slots", [(4, 1), (5, 2), (16, 2), (17, 3), (64, 3), (65, 4)])
def test_any_number_of_categories_fits_narrow_slots(n_keys, slots):
    keys = np.array([f"k{i:03d}" for i in range(n_keys)])
    frame = pd.DataFrame({"c": np.random.default_rng(0).permutation(np.repeat(keys, 2))})
    tok = FieldTokenizer(max_tokens=4).fit(frame)
    assert tok.field_slots_ == [slots] and max(tok.cat_cardinalities_) <= 4 + 1
    codes = tok.transform(frame)[1]
    assert (tok.decode(codes, np.random.default_rng(0))["c"] == frame["c"]).all()
    assert (tok.transform(pd.DataFrame({"c": ["new"]}))[1] == 0).all()
    if slots <= 2:  # the codes of 0.16
        rank = np.searchsorted(keys, frame["c"])
        want = np.stack([rank // 4, rank % 4][-slots:], axis=1) + 1
        np.testing.assert_array_equal(codes, want)


def test_impossible_codes_of_many_categories_keep_what_is_possible():
    keys = np.array([f"k{i:03d}" for i in range(16 + 16 + 4 + 2)])  # 0..37 is 0..211 in base 4
    tok = FieldTokenizer(max_tokens=4).fit(pd.DataFrame({"c": np.repeat(keys, 2)}))

    def draw(*digits):
        codes = np.tile(np.array(digits) + 1, (300, 1))
        return tok.decode(codes, np.random.default_rng(0))["c"]

    assert set(draw(1, 3, 2)) == {"k030"}
    assert set(draw(2, 1, 3)) == set(keys[36:])  # 21x exists for x = 0 and 1
    assert set(draw(2, 2, 0)) == set(keys[32:])  # 22x does not, 2xx does


def test_a_tokenizer_saved_by_0_16_still_loads():
    """There, categories had at most two slots and digits no limits."""
    keys = [f"k{i:03d}" for i in range(300)]
    frame = pd.DataFrame({"c": keys * 2, "v": np.arange(600) * 5})
    tok = FieldTokenizer(max_tokens=16).fit(frame)
    meta, _ = tok.get_state()
    category, digits = meta["columns"]
    category.update(bases=[16], parts=[list(range(19)), list(range(16))])
    digits.pop("limits")
    old = FieldTokenizer.from_state(json.loads(json.dumps(meta)), {})
    assert old.cat_cardinalities_[:2] == [20, 17]
    pd.testing.assert_frame_equal(
        old.decode(old.transform(frame)[1], np.random.default_rng(0)), frame, check_dtype=False
    )


_TINY = dict(
    model="gpt", model_params={"d_model": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0},
    n_epochs=2, batch_size=64, learning_rate=0.01, device="cpu", n_threads=1, random_state=0,
)


def _table(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.integers(0, 5, n)})
    return X, np.digitize(X["a"], [-0.5, 0.5])


def test_a_class_without_weight_keeps_a_small_probability():
    X, y = _table()
    first = MasaClassifier(**_TINY).fit(X, y)
    known = y < 2
    n, counts = known.sum(), np.bincount(y[known])
    tuned = MasaClassifier(**_TINY).fit(X[known], y[known], init_model=first)
    want = np.array([*counts, 0.5]) / (n + 0.5)
    np.testing.assert_allclose(tuned.model_.log_prior.exp(), want, rtol=1e-5)

    ignored = MasaClassifier(**_TINY, class_weight={0: 1, 1: 1, 2: 0}).fit(X, y)
    binary = MasaClassifier(**_TINY, class_weight={False: 1, True: 0}).fit(X, y == 2)
    for est in (tuned, ignored, binary):
        assert (est.predict_proba(X)[:, -1] > 0).all()


def _net(fields, **kwargs):
    torch.manual_seed(0)
    net = TabularGPT([4] * sum(fields), fields, 1, d_model=16, n_layers=1, n_heads=2, **kwargs)
    for p in net.parameters():  # away from the uniform initial distribution
        torch.nn.init.normal_(p, std=0.3)
    return net.eval()


@pytest.mark.parametrize("fields, distinct", [([2], 1), ([1, 2], 2), ([1, 1, 1], None)])
def test_equal_column_orders_are_computed_once(fields, distinct, monkeypatch):
    net = _net(fields)
    x = torch.randint(0, 4, (30, sum(fields)))
    with torch.no_grad():
        want = torch.stack([
            sum(net.log_likelihood(x, torch.full((30,), k), o) for o in net.eval_orders) / 8
            for k in (0, 1)
        ], dim=-1)
        calls, original = [], TabularGPT.log_likelihood
        monkeypatch.setattr(
            TabularGPT, "log_likelihood",
            lambda *a, **kwargs: calls.append(1) or original(*a, **kwargs),
        )
        got = net.class_log_likelihood(x)
    assert torch.equal(got, want)  # the same mean, to the last bit
    n_orders = len({tuple(o) for o in net.eval_orders.tolist()})
    assert distinct in (n_orders, None) and n_orders < 8
    assert len(calls) == 2 * n_orders


def test_the_number_of_orders_can_change_after_the_fit(tmp_path):
    X, y = _table()
    X["c"], X["d"] = X["a"] * X["b"], X["b"] % 2  # enough columns for many orders
    est = MasaClassifier(**_TINY, n_ens=2).fit(X, y)
    est.save_model(str(tmp_path / "m"))

    def predict(model, n_orders):
        for net in model.models_:
            net.n_orders = n_orders
        return model.predict_proba(X)

    fitted = est.predict_proba(X)
    for n_orders in (2, 32, 8, 2, 32):
        p = predict(est, n_orders)
        again = predict(MasaClassifier.load_model(str(tmp_path / "m")), n_orders)
        np.testing.assert_array_equal(p, again)  # the same number, the same output
        assert np.array_equal(p, fitted) == (n_orders == 8)
    net = est.models_[0]
    orders = net._orders()
    assert orders.shape == (32, 4) and torch.equal(orders[:8], net.eval_orders)
    for order, reverse in zip(orders[::2].tolist(), orders[1::2].tolist(), strict=True):
        assert order == reverse[::-1]


def test_a_single_order_at_prediction_is_the_first_one_in_fit():
    """Two orders score ``eval_set`` by default, but one is all this model has."""
    net = _net([1, 1, 1, 1], n_orders=1)
    net.fitting = True
    assert torch.equal(net._orders(), net.eval_orders)
