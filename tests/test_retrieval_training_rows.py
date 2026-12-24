"""An ``eval_set`` that is the training table must not read its own labels.

``predict`` does not know which rows it was trained on, so there a row does find itself.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
from masamlp.core.trainer import predict_transformed
from masamlp.data.dataset import TabularData

# Without dropout, and with every row as a candidate, so that training draws nothing.
PARAMS = {
    "modernnca": {"dim": 4, "sample_rate": 1.0, "candidate_chunk_size": 1},
    "tabr": {"d_main": 4, "context_size": 5, "dropout0": 0.0, "context_dropout": 0.0,
             "candidate_chunk_size": 7},
    "gnn": {"trunk": "realmlp", "trunk_params": {"hidden_sizes": [8], "dropout": 0.0},
            "key_columns": {"force": ["group"]}, "id_min_count": 0},
}  # fmt: skip
MODELS = sorted(PARAMS)


def table(seed, n=60):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    X["group"] = pd.Categorical(rng.integers(0, 20, n).astype(str), [str(i) for i in range(20)])
    return X, rng.normal(size=n)  # the inputs say nothing about the target


def scored(name, eval_X, X, y, **kw):
    """The fitted estimator and what it predicted for each eval_set after its only epoch."""
    seen = []

    def record(y_true, y_pred):
        seen.append(y_pred)
        return 0.0

    model = MasaRegressor(model=name, model_params=PARAMS[name], n_epochs=1, device="cpu",
                          random_state=0, eval_metric=record, **kw)  # fmt: skip
    return model.fit(X, y, eval_set=[(x, np.zeros(len(x))) for x in eval_X]), seen


def as_in_training(model):
    """The prediction for every row of the corpus as a training step computes it."""
    net = model.model_
    net.train()
    net.current_batch_indices = torch.arange(len(net.cand_y))
    raw = net(net.cand_x_num, net.cand_x_cat).detach().numpy()[:, 0]
    net.current_batch_indices = None
    net.eval()
    return raw * model.target_std_[0] + model.target_mean_[0]


@pytest.mark.parametrize("name", MODELS)
def test_the_training_table_is_scored_without_the_own_label(name):
    (X, y), (new, _) = table(0), table(1)
    model, (own, other, again) = scored(name, [X, new, X.copy()], X, y)
    np.testing.assert_allclose(own, as_in_training(model), atol=1e-5)
    np.testing.assert_array_equal(own, again)
    assert np.abs(own - model.predict(X)).max() > 0.01  # there, a row finds itself
    np.testing.assert_allclose(other, model.predict(new), atol=1e-5)


@pytest.mark.parametrize("name", MODELS)
def test_only_rows_of_the_corpus_leave_themselves_out(name):
    X, y = table(0)
    model, (own,) = scored(name, [X], X, y, candidate_budget=40)
    corpus, ordinary = as_in_training(model), model.predict(X)
    x_num = torch.from_numpy(model.preprocessor_.transform(X)[0])
    place = [(model.model_.cand_x_num == row).all(1).nonzero().flatten().tolist() for row in x_num]
    assert sum(map(len, place)) == 40
    want = [corpus[p[0]] if p else ordinary[i] for i, p in enumerate(place)]
    np.testing.assert_allclose(own, want, atol=1e-5)


def test_an_interrupted_evaluation_leaves_nothing_behind():
    X, y = table(0)
    net = scored("modernnca", [], X, y)[0].model_

    def interrupt(raw):
        raise KeyboardInterrupt

    data = TabularData(net.cand_x_num, net.cand_x_cat)
    with pytest.raises(KeyboardInterrupt):
        predict_transformed(net, data, interrupt, rows=torch.arange(len(data)))
    assert net.query_rows is None


def test_labels_without_a_pattern_look_like_that():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(400, 4)), rng.integers(0, 2, 400)
    model = MasaClassifier(model="modernnca", n_epochs=2, eval_metric="accuracy", device="cpu",
                           random_state=0).fit(X, y, eval_set=[(X, y)])  # fmt: skip
    assert max(model.evals_result_["valid_0"]["accuracy"]) < 0.6
    assert (model.predict(X) == y).mean() > 0.9


def test_a_greedy_selection_on_the_training_table_scores_without_the_own_label():
    from masamlp import RealPackRegressor

    X, y = table(0)
    base = MasaRegressor(model="modernnca", model_params=PARAMS["modernnca"], n_epochs=1,
                         device="cpu", random_state=0)
    # At a tiny temperature every row that finds itself is predicted without an error.
    space = {"temperature": [1e-3, 1e3]}
    pack = RealPackRegressor(base, search_space=space, n_members=2, top_k=1, selection="greedy")
    records = pack.fit(X, y, eval_set=(X, y)).selection_records_
    scores = [record["score"] for record in records]
    assert [record["rank"] for record in records].index(1) == int(np.argmin(scores))
    assert not hasattr(pack.estimator_, "_eval_rows")
