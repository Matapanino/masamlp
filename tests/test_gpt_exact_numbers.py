"""model="gpt" with exact_numbers: one slot per column of numbers that do not repeat, and the
number itself next to the code of every numeric column with one slot."""

from __future__ import annotations

import copy
import itertools

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.generative import field_log_likelihood, sample
from masamlp.models.gpt import TabularGPT

_SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "n_orders": 4}
_EXACT = {**_SMALL, "label_position": "any", "exact_numbers": True}
_KW = dict(
    model="gpt", model_params=_EXACT, n_epochs=12, batch_size=64, learning_rate=3e-3,
    lr_scheduler="onecycle", grad_clip=1.0, device="cpu", amp=False, n_threads=2,
)
_CENTERS = [None, [-1.5, 0.2, 2.0], None, [-0.7, 0.9]]


def _net(**kwargs):
    torch.manual_seed(0)
    net = TabularGPT([4, 5, 3, 3], [1, 1, 1, 1], 1, **{
        **_EXACT, "slot_centers": _CENTERS, **kwargs
    })
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return net.eval()


def _every_row():
    """All codes (the second column also has a missing value, code 4), numbers at the centres."""
    x = torch.tensor(list(itertools.product(range(1, 4), range(1, 5), range(1, 3), range(1, 3))))
    first = torch.tensor([*_CENTERS[1], 0.0])[x[:, 1] - 1]
    return x, torch.stack([first, torch.tensor(_CENTERS[3])[x[:, 3] - 1]], 1)


@pytest.mark.parametrize("label_position", ["first", "any"])
def test_rows_and_labels_together_sum_to_one(label_position):
    net = _net(label_position=label_position)
    x, z = _every_row()
    order = net._slot_order(torch.tensor([[0.4, 0.8, 0.1, 0.6, 0.5][: net.n_fields]]))
    with torch.no_grad():
        total = sum(
            net.log_likelihood(x, torch.full((len(x),), k), order, z).sum(1).exp().sum()
            for k in range(2)
        )
    assert total.item() == pytest.approx(1.0 if label_position == "any" else 2.0, abs=1e-4)


def test_a_number_is_read_after_its_own_prediction():
    net = _net()
    x, z = _every_row()
    y = torch.zeros(len(x), dtype=torch.int64)
    order = torch.tensor([[2, 1, 4, 3, 0]])
    with torch.no_grad():
        before = net.log_likelihood(x, y, order, z)
        moved = net.log_likelihood(x, y, order, z + torch.tensor([0.1, 0.0]))
    known = x[:, 1] < 4
    assert torch.equal(moved[:, [2, 1]], before[:, [2, 1]])
    assert (moved[known][:, [4, 3, 0]] != before[known][:, [4, 3, 0]]).all()
    assert torch.equal(moved[~known], before[~known])  # missing: there is no number


def test_neighbouring_bins_share_what_is_learned():
    """The output weights of a bin follow its centre: without weights of its own, the
    logits are a smooth function of the centre."""
    net = _net(slot_centers=[None, np.linspace(-2, 2, 4).tolist(), None, [-0.7, 0.9]])
    with torch.no_grad():
        net.head.zero_()
        net.frequency.zero_()  # leaves a straight line
        weights = net._output_weights()
    steps = weights[1, 1:5].diff(dim=0)
    torch.testing.assert_close(steps, steps[:1].expand_as(steps))
    assert steps.abs().max() > 0.01
    assert (weights[[0, 2]] == 0).all() and (weights[:, 0] == 0).all()


def test_off_by_default():
    torch.manual_seed(0)
    plain = TabularGPT([4, 5, 3, 3], [1, 1, 1, 1], 1, **_SMALL)
    torch.manual_seed(0)
    off = TabularGPT([4, 5, 3, 3], [1, 1, 1, 1], 1, **_SMALL, slot_centers=_CENTERS)
    torch.testing.assert_close(plain.state_dict(), off.state_dict(), rtol=0, atol=0)


def _table(n, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.lognormal(size=n),
                      "c": rng.choice(["x", "y", "z"], n), "d": rng.integers(0, 5, n) * 1.0})
    y = np.where(X["a"] + 0.5 * (X["c"] == "y") + 0.3 * rng.normal(size=n) > 0, "yes", "no")
    X.loc[::9, "b"] = np.nan
    return X, y


def test_fit_predict_save_and_continue(tmp_path):
    X, y = _table(800)
    kw = {**_KW, "n_ens": 2, "eval_metric": "logloss"}
    model = MasaClassifier(**kw).fit(X, y, eval_set=[_table(200, 1)])
    test, truth = _table(400, 2)
    p = model.predict_proba(test)
    assert model.score(test, truth) > 0.8
    model.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_allclose(loaded.predict_proba(test), p, atol=1e-6)
    still = MasaClassifier(**{**kw, "n_epochs": 0}).fit(X, y, init_model=loaded)
    np.testing.assert_allclose(still.predict_proba(test), p, atol=1e-6)
    with pytest.raises(ValueError, match="exact_numbers"):
        off = {**_EXACT, "exact_numbers": False}
        MasaClassifier(**{**kw, "model_params": off}).fit(X, y, init_model=model)
    # Two numbers of one bin are not the same to the model.
    pair = test.iloc[[0, 0]].assign(a=[0.0, 1e-3])
    assert np.ptp(model.preprocessor_.transform(pair)[1], axis=0).max() == 0
    assert np.ptp(model.predict_proba(pair)[:, 1]) > 0


def test_rows_and_evidence():
    X, y = _table(1000)
    model = MasaClassifier(**{**_KW, "model_params": {**_EXACT, "read": "first"}}).fit(X, y)
    rows = sample(model, 1000, label="yes", random_state=0)
    assert list(rows.columns) == list(X.columns)
    assert rows["a"].mean() > 0.3 and rows["b"].dropna().gt(0).all() and rows["b"].isna().any()
    evidence = field_log_likelihood(model, X.iloc[:30])
    prior = model.model_.log_prior
    logit = evidence.sum(1) @ [-1, 1] + (prior[1] - prior[0]).item()
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)), model.predict_proba(X.iloc[:30])[:, 1],
                               atol=1e-5)


def test_the_members_share_how_the_columns_are_read():
    X, y = _table(100)
    members = [{}, {"model_params": {"exact_numbers": False}}]
    with pytest.raises(ValueError, match="exact_numbers"):
        MasaClassifier(**_KW, n_ens=2, member_params=members).fit(X, y)


def test_few_values_keep_their_tokens_and_come_with_their_numbers():
    X, y = _table(200)
    net = MasaClassifier(**{**_KW, "n_epochs": 1}).fit(X[["c", "d"]], y).model_
    assert net.number_slots.tolist() == [1] and net.is_number[0].tolist() == [False, *[True] * 5]
    assert (net.centers[0, 1:].diff() > 0).all()


def test_a_table_without_such_numbers():
    X, y = _table(200)
    X = X[["c"]].assign(two=np.resize([0.0, 1.0], 200))
    model = MasaClassifier(**{**_KW, "n_epochs": 1}).fit(X, y)
    assert model.predict_proba(X).shape == (200, 2) and not model.model_.has_numbers
    assert copy.deepcopy(model).predict(X).shape == (200,)


def test_more_classes_than_values_in_every_column():
    """The label's codes do not index the numbers of the columns."""
    X = pd.DataFrame({"q": np.resize([1.0, 2.0, 3.0], 400)})
    est = MasaClassifier(model="gpt", n_epochs=1, device="cpu", random_state=0,
                         model_params={"label_position": "any", "exact_numbers": True,
                                       "d_model": 8, "n_layers": 1, "n_heads": 1})  # fmt: skip
    est.fit(X, np.resize(np.arange(7), 400))
    assert set(sample(est, 50, label=6, random_state=0)["q"]) <= {1.0, 2.0, 3.0}


def test_autocast_does_not_round_the_numbers():
    net = _net()
    net.blocks = torch.nn.ModuleList()  # leaves the embedding of the tokens
    x, order = torch.tensor([[1, 1, 1, 1, 1]] * 2), torch.arange(5)[None].expand(2, -1)
    z = torch.tensor([[1.5, 1.5], [1.503, 1.503]])
    with torch.no_grad():
        exact = net._output_weights(), net._hidden(x, torch.zeros(2).long(), order, z)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            rounded = net._output_weights(), net._hidden(x, torch.zeros(2).long(), order, z)
    for a, b in zip(exact, rounded, strict=True):
        torch.testing.assert_close(a, b)
