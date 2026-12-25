import numpy as np
import pytest
import torch

from masamlp.classifier import MasaClassifier
from masamlp.core.objectives import make_objective
from masamlp.models import build_model
from masamlp.regressor import MasaRegressor

_PARAMS = {"dim": 32, "d_block": 64}
_KW = dict(model="modernnca", model_params=_PARAMS, device="cpu", random_state=0)


def test_classification_learns_and_probas_normalized(clf_data):
    X, y, X_test, y_test = clf_data
    m = MasaClassifier(n_epochs=30, **_KW).fit(X, y)
    assert float((m.predict(X_test) == y_test).mean()) > 0.75
    proba = m.predict_proba(X_test)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert m.model_.current_batch_indices is None


def test_multiclass(multiclass_data):
    X, y, X_test, y_test = multiclass_data
    m = MasaClassifier(n_epochs=30, **_KW).fit(X, y)
    assert m.predict_proba(X_test).shape == (len(y_test), 3)
    assert (m.predict(X_test) == y_test).mean() > 0.6


def test_regression_beats_baseline(reg_data):
    X, y, X_test, y_test = reg_data
    m = MasaRegressor(n_epochs=40, **_KW).fit(X, y)
    rmse = float(np.sqrt(np.mean((m.predict(X_test) - y_test) ** 2)))
    assert rmse < float(np.sqrt(np.mean((y_test - y.mean()) ** 2)))


def test_plr_lite_embedding(reg_data):
    X, y, X_test, _ = reg_data
    m = MasaRegressor(num_embedding="plr-lite", n_epochs=10, **_KW).fit(X, y)
    assert np.isfinite(m.predict(X_test)).all()
    assert m.model_.embedding.num_embedding.lite is True


def test_roundtrip_keeps_candidates(tmp_path, clf_data):
    X, y, X_test, _ = clf_data
    m = MasaClassifier(n_epochs=5, **_KW).fit(X, y)
    m.save_model(tmp_path / "m")
    loaded = MasaClassifier.load_model(tmp_path / "m")
    assert loaded.model_.has_candidates
    # 1-ulp tolerance: the loaded corpus buffers live at a different memory
    # alignment, which can flip the last bit of BLAS results (platform-dependent).
    np.testing.assert_allclose(
        m.predict_proba(X_test), loaded.predict_proba(X_test), rtol=0, atol=1e-6
    )


def test_candidate_sampling_respects_rate(clf_data):
    X, y, _, _ = clf_data
    m = MasaClassifier(n_epochs=2, model="modernnca", device="cpu", random_state=0,
                       model_params={**_PARAMS, "sample_rate": 0.25})
    m.fit(X, y)  # runs with a quarter of the candidates per step
    model = m.model_
    model.train()
    model.current_batch_indices = torch.arange(10)
    idx = model._candidate_indices(torch.device("cpu"))
    expected = 10 + int((len(y) - 10) * 0.25)
    assert idx.shape[0] == expected
    assert torch.equal(idx[:10], torch.arange(10))  # batch always included first
    model.current_batch_indices = None


def test_invalid_sample_rate_rejected():
    with pytest.raises(ValueError, match="sample_rate"):
        build_model("modernnca", {"sample_rate": 0.0}, 4, [], 1, None)


@pytest.mark.parametrize("n, sample_rate", [(51, 0.01), (1, 1.0)])
def test_a_step_without_a_candidate_names_the_reason(rng, n, sample_rate):
    X = rng.normal(size=(n, 3))
    m = MasaRegressor(model="modernnca", model_params={"sample_rate": sample_rate}, n_epochs=1,
                      batch_size=50, device="cpu", random_state=0)  # fmt: skip
    with pytest.raises(ValueError, match=f"sample_rate={sample_rate} of {n} training row"):
        m.fit(X, X[:, 0])


def test_forward_without_candidates_raises():
    model = build_model("modernnca", dict(_PARAMS), 4, [], 1, None)
    with pytest.raises(RuntimeError, match="candidates"):
        model(torch.randn(4, 4), torch.zeros(4, 0, dtype=torch.int64))


def test_multioutput_regression_supported(rng):
    X = rng.normal(size=(300, 4))
    Y = np.stack([X[:, 0], -X[:, 1]], axis=1) + rng.normal(0, 0.1, (300, 2))
    m = MasaRegressor(n_epochs=20, **_KW).fit(X[:200], Y[:200])
    pred = m.predict(X[200:])
    assert pred.shape == (100, 2)
    assert np.isfinite(pred).all()


def _count_data(rng, n=400):
    X = rng.normal(size=(n, 3))
    return X, rng.poisson(np.exp(1.0 + 0.5 * X[:, 0])).astype(float)


@pytest.mark.parametrize("columns", [1, 2])
def test_a_log_link_predicts_the_mean_of_the_neighbors(rng, columns):
    X, y = _count_data(rng)
    y = y if columns == 1 else np.stack([y, 100.0 * y], axis=1)
    m = MasaRegressor(objective="poisson", n_epochs=5, **_KW).fit(X[:300], y[:300])
    pred = m.predict(X[300:])
    assert pred.shape == y[300:].shape
    np.testing.assert_allclose(pred.mean(axis=0), y.mean(axis=0), rtol=0.15)
    assert (pred >= 0).all() and (pred <= y.max(axis=0)).all()


@pytest.mark.parametrize("mode", ["training", "streamed", "with gradient"])
def test_the_raw_output_of_a_log_link_is_the_log_of_the_mean(mode):
    out = {}
    for link in ("identity", "exp"):
        torch.manual_seed(0)
        model = build_model("modernnca", {"dim": 4, "transform_name": link}, 3, [], 1)
        x, cat = torch.randn(20, 3), torch.empty(20, 0, dtype=torch.int64)
        model.set_candidates(x, cat, torch.arange(20.0)[:, None])
        model.train(mode == "training")
        model.current_batch_indices = torch.arange(6) if mode == "training" else None
        with torch.set_grad_enabled(mode != "streamed"):
            out[link] = model(x[:6], cat[:6]).detach()
    torch.testing.assert_close(out["exp"].exp(), out["identity"])


def test_a_log_link_of_neighbors_without_events_is_finite():
    model = build_model("modernnca", {"dim": 4, "transform_name": "exp"}, 3, [], 1)
    x, cat = torch.randn(20, 3), torch.empty(20, 0, dtype=torch.int64)
    model.set_candidates(x, cat, torch.zeros(20, 1))
    out = model.eval()(x, cat)
    assert torch.isfinite(out).all() and (out.exp() < 1e-6).all()


def _never(y_true, raw_pred):
    raise AssertionError("the training has started")


@pytest.mark.parametrize("transform", ["sigmoid", "softmax"])
def test_links_it_cannot_serve_are_rejected_before_training(reg_data, clf_data, transform):
    objective = make_objective(_never, transform=transform)
    with pytest.raises(ValueError, match=f"modernnca.*{transform}"):
        MasaRegressor(objective=objective, **_KW).fit(*reg_data[:2])


def test_one_sigmoid_per_class_is_rejected_before_training(multiclass_data):
    # Its outputs are log-probabilities, whose sigmoid never exceeds one half.
    objective = make_objective(_never, transform="sigmoid", out_dim=3)
    with pytest.raises(ValueError, match="modernnca.*sigmoid"):
        MasaClassifier(objective=objective, **_KW).fit(*multiclass_data[:2])


@pytest.mark.parametrize("columns", [1, 2])
def test_outputs_that_are_not_targets_are_rejected_before_training(rng, columns):
    X, y = rng.normal(size=(50, 3)), rng.normal(size=(50, columns))
    objective = make_objective(_never, out_dim=3)
    with pytest.raises(ValueError, match=f"modernnca.*3 output.*{columns} target"):
        MasaRegressor(objective=objective, **_KW).fit(X, y)
