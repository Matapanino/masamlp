"""model="gpt": a class-conditional autoregressive Transformer as a classifier."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from masamlp import MasaClassifier, MasaRegressor, gpt_params
from masamlp.generative import field_log_likelihood, sample
from masamlp.models.gpt import TabularGPT

_SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "dropout": 0.0, "n_orders": 4}
_KW = dict(
    model="gpt", model_params=_SMALL, n_epochs=12, batch_size=128, learning_rate=3e-3,
    lr_scheduler="onecycle", grad_clip=1.0, device="cpu", amp=False, n_threads=2,
)


def _net(sizes=(4, 3, 5, 3), fields=(1, 2, 1), out_dim=1, **kwargs):
    torch.manual_seed(0)
    net = TabularGPT(list(sizes), list(fields), out_dim, **{**_SMALL, **kwargs})
    for p in net.parameters():  # away from the uniform initial distribution
        torch.nn.init.normal_(p, std=0.3)
    return net.eval()


def _every_row(sizes):
    return torch.tensor(list(itertools.product(*[range(1, s) for s in sizes])))


@pytest.mark.parametrize("label", [0, 1])
def test_likelihood_sums_to_one_over_all_rows_in_every_order(label):
    net = _net()
    x = _every_row((4, 3, 5, 3))
    y = torch.full((len(x),), label)
    with torch.no_grad():
        for order in net.eval_orders:
            total = net.log_likelihood(x, y, order).sum(1).exp().sum()
            assert total.item() == pytest.approx(1.0, abs=1e-4)


def test_orders_are_reversed_pairs_that_keep_split_columns_together():
    net = _net(n_orders=6)
    field = np.array([0, 1, 1, 2])
    fields = [field[o].tolist() for o in net.eval_orders.numpy()]
    for order, by_field in zip(net.eval_orders.tolist(), fields, strict=True):
        assert sorted(order) == [0, 1, 2, 3]
        assert order.index(2) == order.index(1) + 1  # coarse before fine
        assert len([k for k, _ in itertools.groupby(by_field)]) == 3
    for a, b in zip(fields[::2], fields[1::2], strict=True):
        assert [k for k, _ in itertools.groupby(a)] == [k for k, _ in itertools.groupby(b)][::-1]


def test_a_slot_sees_only_earlier_slots():
    net = _net()
    x = _every_row((4, 3, 5, 3))[:40]
    y = torch.zeros(len(x), dtype=torch.long)
    order = net.eval_orders[0]
    with torch.no_grad():
        ref = net.log_likelihood(x, y, order)
        for position, slot in enumerate(order.tolist()):
            changed = x.clone()
            changed[:, slot] = changed[:, slot].roll(1)
            out = net.log_likelihood(changed, y, order)
            earlier = order[:position]
            assert torch.equal(out[:, earlier], ref[:, earlier])


def test_raw_output_is_the_log_posterior_odds():
    net = _net()
    net.log_prior.copy_(torch.log(torch.tensor([0.8, 0.2])))
    x = _every_row((4, 3, 5, 3))[:9]
    with torch.no_grad():
        by_class = [
            torch.stack([net.log_likelihood(x, torch.full((9,), k), o).sum(1)
                         for o in net.eval_orders]).mean(0) for k in (0, 1)
        ]
        want = by_class[1] - by_class[0] + np.log(0.2 / 0.8)
        got = net(torch.empty(9, 0), x)
    torch.testing.assert_close(got[:, 0], want, atol=1e-4, rtol=0)


def test_unseen_values_do_not_score():
    net = _net()
    x = _every_row((4, 3, 5, 3))[:5]
    x[:, 3] = 0
    with torch.no_grad():
        out = net.log_likelihood(x, torch.zeros(5, dtype=torch.long), net.eval_orders[0])
    assert (out[:, 3] == 0).all() and torch.isfinite(out).all()


def _xor(n=1500, seed=0):
    """Only the interaction of two columns carries the label."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    y = np.where(rng.random(n) < 0.9, a ^ b, 1 - (a ^ b))
    X = pd.DataFrame({"a": np.array(["x", "y"])[a], "noise": rng.normal(size=n), "b": b * 2.5})
    return X, np.array(["no", "yes"])[y]


def test_learns_an_interaction_and_is_calibrated(tmp_path):
    X, y = _xor()
    Xt, yt = _xor(seed=1)
    m = MasaClassifier(**{**_KW, "n_epochs": 30}, eval_metric="auc")
    m.fit(X, y, eval_set=[(Xt, yt)])
    p = m.predict_proba(Xt)[:, 1]
    assert roc_auc_score(yt == "yes", p) > 0.86  # 0.90 is the ceiling at 10% label noise
    match = (Xt["a"] == "y") ^ (Xt["b"] > 0)
    assert p[match].mean() == pytest.approx(0.9, abs=0.06)
    assert p[~match].mean() == pytest.approx(0.1, abs=0.06)
    assert m.score(Xt, yt) > 0.85
    # A row's prediction does not depend on the rows around it.
    np.testing.assert_allclose(m.predict_proba(Xt.iloc[5:8])[:, 1], p[5:8], atol=1e-5)
    m.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_allclose(loaded.predict_proba(Xt)[:, 1], p, atol=1e-6)
    np.testing.assert_allclose(
        sample(loaded, 5, random_state=1)["noise"], sample(m, 5, random_state=1)["noise"]
    )


def test_multiclass_ensemble():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(900, 3)).round(1), columns=list("abc"))
    y = np.digitize(X["a"] + X["b"], [-0.8, 0.8])
    m = MasaClassifier(**{**_KW, "n_ens": 2}).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (900, 3)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    assert (p.argmax(1) == y).mean() > 0.75


def test_prior_and_marginals_follow_the_sample_weights():
    X, y = _xor(400)
    w = np.where(y == "yes", 3.0, 1.0)
    m = MasaClassifier(**{**_KW, "n_epochs": 0}).fit(X, y, sample_weight=w)
    share = w[y == "yes"].sum() / w.sum()
    assert m.model_.log_prior.exp()[1].item() == pytest.approx(share, abs=1e-6)
    balanced = MasaClassifier(**{**_KW, "n_epochs": 0}, class_weight="balanced").fit(X, y)
    np.testing.assert_allclose(balanced.model_.log_prior.exp().numpy(), 0.5, atol=1e-6)


def test_samples_follow_the_class_conditional_distribution():
    X, y = _xor()
    m = MasaClassifier(**_KW).fit(X, y)
    rows = sample(m, 600, label="yes", random_state=0)
    assert list(rows.columns) == ["a", "noise", "b"]
    assert set(rows["a"]) <= {"x", "y"} and set(rows["b"]) <= {0.0, 2.5}
    assert ((rows["a"] == "y") ^ (rows["b"] > 0)).mean() == pytest.approx(0.9, abs=0.08)
    assert abs(rows["noise"].mean()) < 0.25 and 0.7 < rows["noise"].std() < 1.3
    pd.testing.assert_frame_equal(rows, sample(m, 600, label="yes", random_state=0))
    both, labels = sample(m, 200, return_labels=True, random_state=0)
    assert len(both) == 200 and set(labels) == {"no", "yes"}


def test_field_log_likelihood_explains_the_prediction():
    X, y = _xor(500)
    m = MasaClassifier(**{**_KW, "n_epochs": 3}).fit(X, y)
    scores = field_log_likelihood(m, X.iloc[:20])
    assert scores.shape == (20, 3, 2)  # rows, columns, classes
    logit = scores.sum(1) @ [-1, 1] + (m.model_.log_prior[1] - m.model_.log_prior[0]).item()
    np.testing.assert_allclose(1 / (1 + np.exp(-logit)), m.predict_proba(X.iloc[:20])[:, 1],
                               atol=1e-5)


def test_preset_and_unsupported_settings():
    X, y = _xor(200)
    params = gpt_params()
    assert params["model"] == "gpt" and params["lr_scheduler"] == "onecycle"
    MasaClassifier(**{**params, "model_params": _SMALL, "n_epochs": 1, "device": "cpu"}).fit(X, y)
    for extra, match in [
        ({"label_smoothing": 0.1}, "label_smoothing"),
        ({"objective": "binary_logistic"}, "objective"),
        ({"num_embedding": "plr"}, "num_embedding"),
        ({"n_ens": 2, "ens_mode": "vectorized"}, "vectorized"),
        ({"model_params": {"d_model": 30, "n_heads": 4}}, "n_heads"),
    ]:
        with pytest.raises(ValueError, match=match):
            MasaClassifier(**{**_KW, **extra}).fit(X, y)
    with pytest.raises(ValueError, match="classif"):
        MasaRegressor(model="gpt", device="cpu").fit(X, np.arange(200.0))
    with pytest.raises(ValueError, match="soft"):
        MasaClassifier(**_KW).fit(X, np.linspace(0, 1, 200))
    with pytest.raises(ValueError, match="gpt"):
        sample(MasaClassifier(model="grn", n_epochs=1, device="cpu").fit(X, y), 3)
