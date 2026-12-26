"""Tokens and column orders of model="gpt" at their edges, and sampling."""

from __future__ import annotations

import copy
import json
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.data.dataset import TabularData
from masamlp.data.tokenizer import FieldTokenizer
from masamlp.generative import sample
from masamlp.models.gpt import TabularGPT


def _every_code(tok):
    """Every combination of the first column's slot values, possible or not."""
    sizes = [len(observed) for observed in tok.columns_[0]["parts"]]
    return np.stack(np.meshgrid(*[np.arange(1, n + 1) for n in sizes]), -1).reshape(-1, len(sizes))


@pytest.mark.parametrize("features", ["auto", []])
def test_a_nullable_boolean_column_comes_back(features):
    x = pd.DataFrame({"a": np.arange(60.0), "b": pd.array([True, False, True] * 20, "boolean")})
    est = MasaClassifier(model="gpt", categorical_features=features, n_epochs=1, device="cpu",
                         model_params={"d_model": 16, "n_layers": 1, "n_heads": 2})
    back = sample(est.fit(x, np.arange(60) % 2), 40)["b"]
    assert back.dtype == "boolean" and set(back) == {True, False}
    x.loc[::4, "b"] = pd.NA
    est.fit(x, np.arange(60) % 2)
    back = sample(est, 200)["b"]
    assert back.dtype == "boolean" and back.isna().any() and set(back.dropna()) == {True, False}
    again = sample(est, 40, given=pd.DataFrame({"b": back[:40]}))["b"]
    known = back[:40].notna()
    assert (again[known] == back[:40][known]).all()
    # Gaps in given need this type, also where the column had none in fit.
    whole, gaps = x["b"].fillna(True), pd.DataFrame({"b": pd.array([True, False, None], "boolean")})
    for values in (whole, whole.astype(bool), np.arange(60) % 2):
        filled = sample(est.fit(x.assign(b=values), np.arange(60) % 2), 3, given=gaps)["b"]
        assert filled.notna().all() and list(filled[:2]) == [True, False]
        assert filled.dtype == ("boolean" if values.dtype != int else object)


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


# --------------------------------------------------------------------------- #
# sample(given=...)
# --------------------------------------------------------------------------- #
def test_each_row_is_drawn_from_its_own_conditional_distribution():
    net = _net([1, 1])
    n = 3000
    given = torch.full((3 * n, 2), -1)
    given[:n, 0] = 2  # column 1 is drawn given column 0 ...
    given[n : 2 * n, 1] = 3  # ... and the other way round, in the same batch
    given[2 * n :, 0] = 0  # a value that fit never saw: column 1 does not read it
    y = torch.ones(len(given), dtype=torch.int64)
    codes = net.sample(y, torch.Generator().manual_seed(0), 1.0, given)
    assert torch.equal(codes[given >= 0], given[given >= 0])
    for start, order in ((0, [0, 1]), (n, [1, 0]), (2 * n, [1, 0])):
        rows, drawn = slice(start, start + n), 0 if start == n else 1
        x = given[rows][:3].clone()
        x[:, drawn] = torch.arange(1, 4)
        with torch.no_grad():
            want = net.log_likelihood(x, y[:3], torch.tensor([order]))[:, drawn].exp()
        share = torch.bincount(codes[rows, drawn], minlength=4)[1:] / n
        np.testing.assert_allclose(share, want, atol=0.03)


def test_labels_are_drawn_from_their_posterior_given_the_columns():
    net = _net([1, 1])
    net.log_share.copy_(torch.log(torch.tensor([0.3, 0.7])))
    n = 3000
    given = torch.tensor([[2, -1]]).repeat(n, 1)
    labels, _ = net.sample_labels(given, torch.Generator().manual_seed(0))
    with torch.no_grad():
        x, order = torch.tensor([[2, 0]] * 2), torch.tensor([[0, 1]])
        joint = net.log_likelihood(x, torch.arange(2), order)[:, 0] + net.log_share
    assert labels.float().mean().item() == pytest.approx(joint.softmax(0)[1].item(), abs=0.03)


@pytest.fixture(scope="module")
def xor():
    """Only ``a`` and ``b`` together tell the label; both have missing cells."""
    rng = np.random.default_rng(0)
    n = 1500
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    y = np.where(rng.random(n) < 0.9, a ^ b, 1 - (a ^ b))
    X = pd.DataFrame({"a": np.array(["x", "y"])[a], "noise": rng.normal(size=n), "b": b * 2.5})
    X = X.mask(rng.random(X.shape) < 0.15)
    params = {"d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "n_orders": 4}
    est = MasaClassifier(
        model="gpt", model_params=params, n_epochs=80, batch_size=128, learning_rate=5e-3,
        lr_scheduler="onecycle", grad_clip=1.0, device="cpu", n_threads=2, random_state=0,
    ).fit(X, np.array(["no", "yes"])[y])
    return est, X


def test_given_columns_stay_and_the_rest_follows_them(xor):
    est, _ = xor
    given = pd.DataFrame(
        {"b": np.float32([0, 2.5] * 300), "a": pd.Categorical(["x"] * 300 + ["y"] * 300)},
        index=np.arange(600) + 7,
    )
    one = given[["b"]]
    rows = sample(est, 600, label="yes", given=one, random_state=0)
    assert list(rows.columns) == ["a", "noise", "b"]
    pd.testing.assert_frame_equal(rows[["b"]], one)  # values, dtype and index
    seen = rows["a"].notna()
    assert 0.05 < 1 - seen.mean() < 0.25  # as often missing as in fit
    match = (rows["a"] == "y") ^ (rows["b"] > 0)
    assert match[seen].mean() == pytest.approx(0.9, abs=0.08)
    pd.testing.assert_frame_equal(
        rows, sample(est, 600, label="yes", given=one, random_state=0)
    )

    rows, labels = sample(est, 600, given=given, return_labels=True, random_state=0)
    pd.testing.assert_frame_equal(rows[["b", "a"]], given)
    match = (given["a"] == "y") ^ (given["b"] > 0)
    assert (labels == np.where(match, "yes", "no")).mean() == pytest.approx(0.9, abs=0.08)


def test_missing_cells_are_filled_row_by_row(xor):
    est, X = xor
    part = X.iloc[100:400]
    filled = sample(est, len(part), given=part, random_state=0)
    assert part.isna().to_numpy().any(axis=0).all() and filled.notna().to_numpy().all()
    assert filled.index.equals(part.index) and filled["b"].dtype == float
    pd.testing.assert_frame_equal(filled.where(part.notna()), part, check_dtype=False)
    assert set(filled["a"]) == {"x", "y"} and set(filled["b"]) == {0.0, 2.5}
    empty = pd.DataFrame(index=range(5))
    pd.testing.assert_index_equal(sample(est, 5, given=empty).columns, X.columns)


def test_given_values_that_fit_never_saw(xor):
    est, _ = xor
    given = pd.DataFrame({"a": ["new", None, "x"], "noise": [np.inf, 99.0, None]})
    rows = sample(est, 3, given=given, random_state=0)
    assert rows["a"].tolist()[::2] == ["new", "x"] and rows["a"][1] in ("x", "y")
    assert rows["noise"].tolist()[:2] == [np.inf, 99.0] and np.isfinite(rows["noise"][2])


def test_given_columns_in_an_ensemble_and_in_a_table_without_names():
    X, y = _table()
    est = MasaClassifier(**_TINY, n_ens=3).fit(X.to_numpy(), y)
    given = X.to_numpy()[:50].copy()
    given[::2, 0] = np.nan
    rows = sample(est, 50, given=given, batch_size=8, random_state=0).to_numpy()
    np.testing.assert_array_equal(rows[1::2], given[1::2])
    np.testing.assert_array_equal(rows[:, 1], given[:, 1])
    assert np.isfinite(rows).all()


_STORE = pd.Series(np.arange(120) % 3 + 1.0)
_FLAG = pd.Series(np.arange(120) % 2 == 0)


@pytest.mark.parametrize("fitted, given", [
    (_STORE, _STORE), (_STORE / 7, _STORE / 7), (_STORE.astype(int), _STORE),
    ((_STORE / 10).astype("float32"),) * 2,
    (_STORE, _STORE.astype("Int64")), (_STORE, _STORE.astype("Float32")),
    (_STORE.astype("Int64"),) * 2, (_STORE.astype(int).astype(object),) * 2,
    (_STORE.astype(int).astype("category"),) * 2, (_FLAG.astype(object),) * 2,
    (pd.to_datetime(_STORE, unit="D"),) * 2, (_STORE.astype(int) + 2**60,) * 2,
    (_STORE.map({1: "a", 2: "b", 3: "1"}),) * 2,
])
def test_a_drawn_category_equals_the_given_ones(fitted, given):
    """They are drawn as text, but the store 1 of a table of numbers is not the text "1"."""
    X = pd.DataFrame({"store": fitted, "a": np.arange(120.0)})
    est = MasaClassifier(**{**_TINY, "n_epochs": 0}, categorical_features=["store"])
    est.fit(X, np.arange(120) % 2)
    gaps = given.astype("Int64") if given.dtype == int else given
    gaps = gaps.mask(np.arange(120) % 4 == 0).set_axis(np.arange(120) // 2)
    filled = sample(est, 120, given=gaps.to_frame("store"), random_state=0)["store"]
    assert set(filled) == set(given) and filled.map(type).nunique() == 1
    assert (filled.to_numpy()[gaps.notna()] == given[gaps.notna().to_numpy()].to_numpy()).all()
    empty = pd.DataFrame({"store": gaps.mask(np.ones(120, dtype=bool))})
    if gaps.dtype != object:
        assert set(sample(est, 120, given=empty, random_state=0)["store"]) == set(given)


def test_a_category_without_a_value_in_fit_stays_missing():
    X = pd.DataFrame({"store": pd.Series([None] * 60, dtype=object), "a": np.arange(60.0)})
    est = MasaClassifier(**{**_TINY, "n_epochs": 0}).fit(X, np.arange(60) % 2)
    filled = sample(est, 2, given=pd.DataFrame({"store": [2.0, None]}))["store"]
    assert filled[0] == 2.0 and pd.isna(filled[1])


def test_categories_that_are_no_numbers_stay_text():
    X = pd.DataFrame({"store": np.resize(["a", "2"], 120), "a": np.arange(120.0)})
    est = MasaClassifier(**{**_TINY, "n_epochs": 0}).fit(X, np.arange(120) % 2)
    filled = sample(est, 99, given=pd.DataFrame({"store": [2.0, None, None] * 33}))["store"]
    assert set(filled) == {2.0, "a"}


def test_wrong_given_columns_are_explained(xor):
    est, X = xor
    with pytest.raises(ValueError, match="4 rows.*n=5"):
        sample(est, 5, given=X.iloc[:4])
    with pytest.raises(ValueError, match="'label'"):
        sample(est, 5, given=X.iloc[:5].assign(label="yes"))


@pytest.mark.parametrize("how", ["class_weight", "sample_weight"])
def test_a_class_without_weight_is_not_generated(how, tmp_path):
    X = pd.DataFrame({"a": np.arange(90) % 4})
    y = np.arange(90) % 3
    kw = {"class_weight": {2: 0.0}} if how == "class_weight" else {}
    est = MasaClassifier(model="gpt", model_params={"d_model": 8, "n_layers": 1, "n_heads": 1},
                         n_epochs=1, device="cpu", random_state=0, **kw)
    est.fit(X, y, sample_weight=np.where(y == 2, 0.0, 1.0) if how == "sample_weight" else None)
    assert (est.predict_proba(X)[:, 2] > 0).all()
    est.save_model(tmp_path / "m")
    for model in (est, MasaClassifier.load_model(tmp_path / "m")):
        # Its prior is that of half a row, so that some of many draws would hit it.
        assert set(sample(model, 5000, return_labels=True, random_state=0)[1]) == {0, 1}
        given = X.iloc[:20].loc[X.index.repeat(200)[:4000] % 20]
        drawn = sample(model, 4000, given=given, return_labels=True, random_state=0)[1]
        assert set(drawn) == {0, 1}


@pytest.mark.parametrize("class_weight", ["balanced", {0: 0.01, 1: 5.0}])
def test_class_weight_does_not_change_how_often_a_class_is_drawn(class_weight, tmp_path):
    X, y = _table(400)
    y, weight = (np.arange(400) % 20 == 0).astype(int), np.where(np.arange(400) % 40 == 0, 3.0, 1.0)
    share = weight[y == 1].sum() / weight.sum()  # 0.095; 0.5 or more with class_weight
    est = MasaClassifier(**{**_TINY, "n_epochs": 0}, n_ens=2, class_weight=class_weight)
    est.fit(X, y, sample_weight=weight)
    est.save_model(tmp_path / "m")
    given = X[["b"]].iloc[np.arange(4000) % 400]
    for model in (est, MasaClassifier.load_model(tmp_path / "m"), pickle.loads(pickle.dumps(est))):
        for kw in ({}, {"given": given}):  # an untrained network finds no evidence in given
            drawn = sample(model, 4000, return_labels=True, random_state=0, **kw)[1]
            assert drawn.mean() == pytest.approx(share, abs=0.015)
    assert est.model_.log_prior.exp()[1] > 0.45  # the predictions follow it


def test_a_model_of_0_16_generates_the_classes_that_had_a_prior():
    net = _net([1, 1])
    state = net.state_dict()
    del state["has_weight"], state["log_share"]
    state["log_prior"] = torch.tensor([0.0, -torch.inf])
    net.load_state_dict(state)
    pickled = copy.deepcopy(net)
    del vars(pickled)["_buffers"]["has_weight"], vars(pickled)["_buffers"]["log_share"]
    for old in (net, pickle.loads(pickle.dumps(pickled))):
        assert old.has_weight.tolist() == [True, False]
        assert old.log_share.tolist() == [0.0, -torch.inf]


def test_a_class_with_little_weight_is_not_below_one_without():
    net = _net([1, 1])
    data = TabularData(torch.zeros(6, 0), torch.ones(6, 2, dtype=torch.int64),
                       torch.tensor([0, 0, 0, 1, 1, 1]),
                       torch.tensor([1.0, 1.0, 1.0, 1e-6, 1e-6, 1e-6]))
    net.fit_init(data)
    tiny = net.log_prior[1].item()
    data.weight[3:] = 0
    net.fit_init(data)
    # Half a row: half the mean weight of those that have one.
    assert net.log_prior.exp().tolist() == pytest.approx([3 / 3.5, 0.5 / 3.5])
    assert tiny == pytest.approx(np.log(0.25 / 3.25), abs=1e-3)


def test_rows_without_weight_leave_the_start_alone():
    net, longer = _net([1, 1]), _net([1, 1])
    x, y = torch.tensor([[1, 2], [2, 3], [2, 1]]), torch.tensor([0, 1, 1])
    w = torch.tensor([0.5, 1.0, 2.0])
    net.fit_init(TabularData(torch.zeros(3, 0), x, y, w))
    longer.fit_init(TabularData(torch.zeros(9, 0), x.repeat(3, 1), y.repeat(3),
                                torch.cat([w, torch.zeros(6)])))
    torch.testing.assert_close(longer.state_dict(), net.state_dict())


def test_a_drawn_label_and_its_row_come_from_one_order(monkeypatch):
    net = _net([1, 1, 1])
    orders = []
    given = torch.tensor([[2, -1, -1]]).repeat(5, 1)
    first = net._given_first
    monkeypatch.setattr(net, "_given_first",
                        lambda *a: orders.append(first(*a)) or orders[-1])
    y, order = net.sample_labels(given, torch.Generator().manual_seed(0))
    net.sample(y, torch.Generator().manual_seed(1), given=given, order=order)
    assert len(orders) == 1 and torch.equal(orders[0], order)
