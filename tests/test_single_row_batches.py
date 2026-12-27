"""Batch normalization cannot train on one row, so no batch may be that small."""

import numpy as np
import pytest

from conftest import TINY_PARAMS
from masamlp import MasaRegressor
from masamlp.core.schedules import _SCHEDULES

BATCH_NORM = {"resnet": {}, "danet": {}, "modernnca": {"n_blocks": 1},
              "gandalf": {"input_batch_norm": True}}  # fmt: skip


def table(n):
    X = np.random.default_rng(0).normal(size=(n, 4))
    return X, X[:, 0]


def batch_sizes(model, X, y, **fit):
    sizes = []

    def record(batch):
        sizes.append(len(batch))
        return batch

    model.set_params(batch_transform=record).fit(X, y, **fit)
    return sizes


@pytest.mark.parametrize("model", BATCH_NORM)
@pytest.mark.parametrize("n, sizes", [(33, [16, 17]), (17, [17]), (32, [16, 16])])
def test_a_single_last_row_joins_the_batch_before_it(model, n, sizes):
    X, y = table(n)
    est = MasaRegressor(model=model, model_params={**TINY_PARAMS[model], **BATCH_NORM[model]},
                        batch_size=16, n_epochs=2, device="cpu")  # fmt: skip
    assert batch_sizes(est, X, y) == 2 * sizes
    assert np.isfinite(est.predict(X)).all()


def test_schedules_count_the_joined_batches(monkeypatch):
    X, y = table(33)
    progress = []
    monkeypatch.setitem(_SCHEDULES, "recorded", lambda t: progress.append(t) or 1.0)
    MasaRegressor(batch_size=16, n_epochs=5, lr_scheduler="recorded", device="cpu").fit(X, y)
    np.testing.assert_allclose(progress, np.arange(10) / 10)


def test_other_models_and_drop_last_keep_their_batches():
    X, y = table(33)
    kw = dict(batch_size=16, n_epochs=1, device="cpu")
    assert batch_sizes(MasaRegressor(model="realmlp", **kw), X, y) == [16, 16, 1]
    assert batch_sizes(MasaRegressor(drop_last=True, **kw), X, y) == [16, 16]


def test_a_continued_fit_makes_the_same_batches(tmp_path):
    X, y = table(33)
    est = MasaRegressor(batch_size=16, n_epochs=4, device="cpu")
    whole = est.fit(X, y).predict(X)
    est.fit(X, y, checkpoint_dir=tmp_path, callbacks=[lambda info: info.stop()])
    np.testing.assert_array_equal(est.fit(X, y, checkpoint_dir=tmp_path).predict(X), whole)


@pytest.mark.parametrize("n, batch_size", [(1, "auto"), (10, 1)])
def test_batches_of_one_row_are_a_clear_error(n, batch_size):
    X, y = table(n)
    with pytest.raises(ValueError, match="batch normalization needs at least two rows"):
        MasaRegressor(batch_size=batch_size, n_epochs=1, device="cpu").fit(X, y)


@pytest.mark.parametrize("model", ["realmlp", "tabm", "ft_transformer", "grn"])
def test_one_row_is_enough_without_batch_normalization(model):
    X, y = table(1)
    est = MasaRegressor(model=model, model_params=TINY_PARAMS[model], n_epochs=1, device="cpu")
    assert np.isfinite(est.fit(X, y).predict(X)).all()
