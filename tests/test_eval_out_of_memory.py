"""Evaluation that runs out of GPU memory continues with smaller batches."""

from __future__ import annotations

import pickle
from contextlib import nullcontext

import numpy as np
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.models.realmlp import RealMLPNet

_KW = dict(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=2, batch_size=16,
           device="cpu", n_threads=1)


@pytest.fixture
def data():
    x = np.random.default_rng(0).normal(size=(64, 3)).astype("float32")
    return x, (x[:, 0] > 0).astype(int)


def _limit(monkeypatch, rows):
    """Evaluation forwards on more than ``rows`` rows fail like a full GPU."""
    forward, sizes = RealMLPNet.forward, []

    def limited(self, x_num, x_cat):
        if not self.training:
            sizes.append(len(x_num))
            if len(x_num) > rows:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return forward(self, x_num, x_cat)

    monkeypatch.setattr(RealMLPNet, "forward", limited)
    return sizes


@pytest.mark.parametrize("kw", [{}, {"n_ens": 2, "ens_mode": "vectorized"}])
def test_halves_the_batch_and_gives_the_same_predictions(monkeypatch, data, kw):
    x, y = data
    plain = MasaClassifier(**_KW, **kw).fit(x, y, eval_set=[(x, y)])
    expected = plain.predict_proba(x)
    sizes = _limit(monkeypatch, 20)
    with pytest.warns(UserWarning, match="eval_batch_size"):
        est = MasaClassifier(**_KW, **kw).fit(x, y, eval_set=[(x, y)])
    # The second epoch starts with the size that fitted in the first.
    assert sizes == [64, 32, 16, 16, 16, 16] + [16, 16, 16, 16]
    # A pack that did not fit says little about its members, which predict one by one.
    with pytest.warns(UserWarning, match="eval_batch_size") if kw else nullcontext():
        np.testing.assert_allclose(est.predict_proba(x), expected, atol=1e-6)
    np.testing.assert_allclose(est.evals_result_["valid_0"]["logloss"],
                               plain.evals_result_["valid_0"]["logloss"], atol=1e-6)


def test_predictions_remember_the_size_that_fitted(monkeypatch, data):
    x, y = data
    est = MasaClassifier(**_KW, n_ens=2).fit(x, y)
    sizes = _limit(monkeypatch, 20)
    with pytest.warns(UserWarning, match="eval_batch_size"):
        est.predict_proba(x)
    assert sizes == [64, 32, 16, 16, 16, 16] * 2  # each member may be on another GPU
    sizes.clear()
    est = pickle.loads(pickle.dumps(est))
    est.predict_proba(x)
    assert sizes == [16] * 8
    sizes.clear()
    est.set_params(eval_batch_size=20).predict_proba(x)  # another request starts over
    assert sizes == [20, 20, 20, 4] * 2


def test_a_table_shorter_than_one_batch_is_remembered_too(monkeypatch, data):
    x, y = data
    est = MasaClassifier(**_KW).fit(x, y)
    sizes = _limit(monkeypatch, 40)
    with pytest.warns(UserWarning, match="eval_batch_size"):
        est.predict_proba(x)
    assert sizes == [64, 32, 32]
    sizes.clear()
    est.predict_proba(x)
    assert sizes == [32, 32]


def test_a_short_last_batch_that_fails_does_not_shrink_the_others(monkeypatch, data):
    """The memory may be short for a moment, or another process may hold it."""
    x, y = data
    est = MasaClassifier(**_KW, eval_batch_size=60).fit(x, y)
    sizes = _limit(monkeypatch, 64)
    limited, failures = RealMLPNet.forward, []

    def full_for_a_moment(self, x_num, x_cat):
        if len(x_num) == 4 and not failures:
            failures.append(sizes.append(4))
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return limited(self, x_num, x_cat)

    monkeypatch.setattr(RealMLPNet, "forward", full_for_a_moment)
    with pytest.warns(UserWarning, match="eval_batch_size"):
        est.predict_proba(x)
    assert sizes == [60, 4, 2, 2]
    sizes.clear()
    est.predict_proba(x)
    assert sizes == [60, 4]


def test_a_single_row_that_does_not_fit_is_an_error(monkeypatch, data):
    x, y = data
    est = MasaClassifier(**_KW).fit(x, y)
    _limit(monkeypatch, 0)
    with pytest.warns(UserWarning), pytest.raises(torch.cuda.OutOfMemoryError):
        est.predict_proba(x)
