"""``sample_weight`` reaches the rows that a retrieval model reads its answers from."""

import copy

import numpy as np
import pytest
import torch

import masamlp.sklearn as sklearn_mod
from masamlp import MasaClassifier, MasaRegressor
from masamlp.models import build_model

PARAMS = {
    "modernnca": {"dim": 4, "candidate_chunk_size": 7},
    "tabr": {"d_main": 4, "context_size": 64, "candidate_chunk_size": 7, "context_dropout": 0.0},
}
MODELS = sorted(PARAMS)


def corpus(name, weight, y=None, rows=None, **params):
    """A small untrained network over 20 fixed rows (or the given ones) in evaluation mode."""
    torch.manual_seed(0)
    x = torch.randn(20, 3)
    y = (torch.arange(20) % 2) if y is None else y
    rows = torch.arange(20) if rows is None else rows
    net = build_model(name, {**PARAMS[name], **params, "n_label_classes": 2}, 3, [], 2)
    weight = None if weight is None else weight[rows]
    net.set_candidates(x[rows], torch.empty(len(rows), 0, dtype=torch.int64), y[rows], weight)
    return net.eval()


def read(net, grad=False):
    x = torch.randn(9, 3, generator=torch.Generator().manual_seed(5))
    with torch.set_grad_enabled(grad):
        return net(x, torch.empty(9, 0, dtype=torch.int64)).detach()


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("grad", [False, True])  # the streamed and the plain path
def test_a_weight_counts_like_that_many_copies(name, grad):
    weight = torch.ones(20)
    weight[3], weight[8], weight[11] = 2.0, 3.0, 0.0
    copies = torch.repeat_interleave(torch.arange(20), weight.long())
    a, b = corpus(name, weight), corpus(name, None, rows=copies)
    torch.testing.assert_close(read(a, grad), read(b, grad), atol=1e-5, rtol=1e-5)
    assert not torch.allclose(read(a, grad), read(corpus(name, None), grad), atol=1e-4)
    torch.testing.assert_close(read(corpus(name, weight * 7), grad), read(a, grad))


def test_rows_without_weight_take_no_place_in_the_context():
    weight = (torch.arange(20) % 3 == 0).float()
    a = corpus("tabr", weight, context_size=4)
    b = corpus("tabr", None, rows=weight.nonzero().flatten(), context_size=4)
    torch.testing.assert_close(read(a), read(b), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", MODELS)
def test_a_new_corpus_brings_its_own_weights(name):
    net = corpus(name, torch.arange(20.0))
    net.set_candidates(net.cand_x_num, net.cand_x_cat, net.cand_y)
    torch.testing.assert_close(read(net), read(corpus(name, None)))


@pytest.mark.parametrize("name", MODELS)
def test_training_does_not_read_the_label_of_a_row_without_weight(name):
    """Also when fewer rows have a weight than the context holds, and never the own label."""
    weight = torch.zeros(20)
    weight[:5] = 1.0
    x, cat = torch.randn(4, 3), torch.empty(4, 0, dtype=torch.int64)
    out = []
    for changed in ([], [2, *range(5, 20)], [1]):
        y = torch.arange(20) % 2
        y[changed] = 1 - y[changed]
        net = corpus(name, weight, y, **({"sample_rate": 1.0} if name == "modernnca" else {}))
        net.train()
        net.current_batch_indices = torch.tensor([2, 7, 12, 19])
        torch.manual_seed(1)
        out.append(net(x, cat).detach())
    torch.testing.assert_close(out[0][:1], out[1][:1])
    assert not torch.allclose(out[0][:1], out[2][:1], atol=1e-4)
    # Nothing but rows without a weight in reach: finite, so the step is not lost.
    lonely = torch.zeros(20)
    lonely[2] = 1.0
    net = corpus(name, lonely).train()
    net.current_batch_indices = torch.tensor([2, 7, 12, 19])
    assert torch.isfinite(net(x, cat)).all()


@pytest.mark.parametrize("name", MODELS)
def test_hidden_labels_do_not_change_a_fit(name, clf_data):
    X, y, X_test, _ = clf_data
    weight = np.ones(len(y))
    weight[::3] = 0.0
    changed = np.where(weight == 0, 1 - y, y)
    kw = dict(model=name, n_epochs=2, device="cpu", random_state=0, model_params=PARAMS[name])
    a, b = (MasaClassifier(**kw).fit(X, t, sample_weight=weight) for t in (y, changed))
    np.testing.assert_array_equal(a.predict_proba(X_test), b.predict_proba(X_test))


def test_balanced_classes_vote_with_equal_strength():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(1500, 4)), (rng.random(1500) < 0.1).astype(int)
    model = MasaClassifier(
        model="modernnca", class_weight="balanced", n_epochs=3, device="cpu", random_state=0
    ).fit(X, y)
    assert abs(model.predict_proba(rng.normal(size=(500, 4)))[:, 1].mean() - 0.5) < 0.05


@pytest.mark.parametrize("name", MODELS)
def test_the_weights_travel_with_the_model(name, clf_data, tmp_path):
    X, y, X_test, _ = clf_data
    weight = np.random.default_rng(0).random(len(y)) + 0.1
    kw = dict(model=name, n_epochs=1, device="cpu", random_state=0, model_params=PARAMS[name])
    fitted = MasaClassifier(**kw, n_ens=2).fit(X, y, sample_weight=weight)
    plain = MasaClassifier(**kw).fit(X, y)
    assert "cand_w" in fitted.model_.state_dict()
    assert "cand_w" not in plain.model_.state_dict()
    for model in (fitted, plain):
        model.save_model(tmp_path / "m")
        again = MasaClassifier.load_model(tmp_path / "m")
        a, b = again.predict_proba(X_test), model.predict_proba(X_test)
        np.testing.assert_allclose(a, b, atol=1e-6)
        moved = copy.deepcopy(model.model_).to(torch.float64)
        assert ("cand_w" in moved.state_dict()) == (model is fitted)
    # A model with weights may start one without, and the other way round.
    single = MasaClassifier(**kw).fit(X, y, sample_weight=weight)
    for start, w in ((single, None), (plain, weight)):
        nxt = MasaClassifier(**kw).fit(X, y, sample_weight=w, init_model=start)
        assert ("cand_w" in nxt.model_.state_dict()) == (w is not None)


@pytest.mark.parametrize("name", MODELS)
def test_a_corpus_of_limited_size_holds_rows_with_a_weight(name, clf_data):
    X, y, _, _ = clf_data
    weight = np.zeros(len(y))
    weight[:120] = np.linspace(0.5, 1.5, 120)
    kw = dict(model=name, n_epochs=1, device="cpu", random_state=0, model_params=PARAMS[name])
    for budget, size in ((60, 60), (150, 120)):
        net = MasaClassifier(**kw, candidate_budget=budget).fit(X, y, sample_weight=weight).model_
        assert len(net.cand_y) == size
        assert bool((net.cand_w > 0).all())


def test_a_weighted_regression_averages_with_the_weights():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    y = np.where(np.arange(600) % 2 == 0, 1.0, -1.0) + 0.01 * rng.normal(size=600)
    weight = np.where(np.arange(600) % 2 == 0, 9.0, 1.0)
    model = MasaRegressor(model="modernnca", n_epochs=2, device="cpu", random_state=0)
    model.fit(X, y, sample_weight=weight)
    assert model.predict(rng.normal(size=(200, 3))).mean() == pytest.approx(0.8, abs=0.08)


@pytest.mark.parametrize("name", ["gnn", *MODELS])
@pytest.mark.parametrize("kind", ["class", "number", "count"])
def test_the_arrays_of_a_fit_stay_with_the_caller(name, kind):
    """What the caller writes into X, y and sample_weight later changes no prediction."""
    rng = np.random.default_rng(0)
    X, new = rng.normal(size=(2, 60, 3)).astype(np.float32)
    y = rng.poisson(3.0, 60).astype(np.float64) if kind == "count" else rng.normal(size=60)
    y = (y > 0).astype(np.int64) if kind == "class" else y
    weight = np.linspace(0.5, 1.5, 60, dtype=np.float32)
    kw = dict(model=name, model_params=PARAMS.get(name), numeric_scaler="none", n_epochs=1,
              device="cpu", random_state=0)  # fmt: skip
    if kind == "class":
        model = MasaClassifier(**kw)
    else:
        model = MasaRegressor(**kw, target_standardize=False)
    model.fit(X, y, sample_weight=weight)
    before = model.predict_proba(new) if kind == "class" else model.predict(new)
    X[:], y[:], weight[:] = 0, 0, np.arange(60) == 0
    after = model.predict_proba(new) if kind == "class" else model.predict(new)
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("name", ["gnn", "modernnca"])
def test_members_on_several_devices_get_the_weights(name, clf_data, monkeypatch):
    X, y, X_test, _ = clf_data
    weight = np.random.default_rng(0).random(len(y)) ** 3
    params = {"modernnca": {"dim": 4, "sample_rate": 1.0}, "gnn": {"neighbor_heads": 0}}[name]
    kw = dict(model=name, n_ens=2, n_epochs=2, device="cpu", random_state=0, model_params=params)
    alone = MasaClassifier(**kw).fit(X, y, sample_weight=weight)
    monkeypatch.setattr(sklearn_mod, "resolve_device_plan", lambda d, n: [torch.device("cpu")] * 2)
    spread = MasaClassifier(**kw).fit(X, y, sample_weight=weight)
    for a, b in zip(alone.models_, spread.models_, strict=True):
        torch.testing.assert_close(a.cand_w, b.cand_w)
    if name == "modernnca":  # no dropout, so no draw differs
        a, b = spread.predict_proba(X_test), alone.predict_proba(X_test)
        np.testing.assert_allclose(a, b, atol=1e-5)
