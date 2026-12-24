"""``num_embedding="ple"``: columns without quantile bins, and transformer models."""

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
from masamlp.models.base import LinearFeatureEmbedding, PiecewiseLinearEmbedding

RNG = np.random.default_rng(0)
CATS = pd.DataFrame({c: RNG.choice(list("xyz"), 80) for c in "pq"})
NUMS = pd.DataFrame(
    {"a": RNG.normal(size=80), "same": np.full(80, 3.0), "empty": np.full(80, np.nan)})
Y = ((CATS["p"] == "x") | (NUMS["a"] > 1)).astype(int)


def fit(X, tmp_path, **settings):
    model = MasaClassifier(**{"model": "realmlp", "model_params": {"hidden_sizes": [8]},
                              "num_embedding": "ple", "n_epochs": 2, "device": "cpu",
                              "random_state": 0, **settings}).fit(X, Y)
    p = model.predict_proba(X)
    assert np.isfinite(p).all()
    model.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(X), p)
    return model


@pytest.mark.parametrize("cat_encoding", ["embedding", "onehot"])
@pytest.mark.parametrize("model", ["realmlp", "tabm", "ft_transformer", "cnn", "gnn"])
def test_a_table_without_numbers(tmp_path, model, cat_encoding):
    params = {"realmlp": {"hidden_sizes": [8]}, "tabm": {"variant": "full", "k": 2, "d": 8},
              "ft_transformer": {"d_block": 16, "n_blocks": 1},
              "cnn": {"channels": 4}, "gnn": {"neighbor_heads": 0}}[model]
    fit(CATS, tmp_path, model=model, model_params=params, cat_encoding=cat_encoding)


@pytest.mark.parametrize("numeric_scaler", ["quantile", "standard", "rssc", "none"])
def test_constant_and_empty_columns(tmp_path, numeric_scaler):
    X = pd.concat([NUMS, CATS], axis=1)
    model = fit(X, tmp_path, numeric_scaler=numeric_scaler)
    other = X.assign(same=1e6)
    assert np.isfinite(model.predict_proba(other)).all()


@pytest.mark.parametrize("cat_encoding", ["embedding", "onehot"])
def test_transformer_tokens(tmp_path, cat_encoding):
    X = pd.concat([NUMS[["a"]], NUMS[["a"]].rename(columns={"a": "b"}) ** 2, CATS], axis=1)
    model = fit(X, tmp_path, model="ft_transformer", cat_encoding=cat_encoding,
                model_params={"d_block": 16, "n_blocks": 1})
    embedding = model.model_.embedding
    assert isinstance(embedding.num_tokens, PiecewiseLinearEmbedding)
    x = torch.randn(5, 2)
    assert embedding.num_tokens(x).shape == (5, 2, 16)
    # Before training it is the ordinary per-column linear token.
    fresh = PiecewiseLinearEmbedding(embedding.num_tokens.bins, 16)
    assert isinstance(fresh.linear, LinearFeatureEmbedding)
    torch.testing.assert_close(fresh(x), fresh.linear(x), rtol=0, atol=0)


def test_flat_numbers_of_tab_transformer(tmp_path):
    X = pd.concat([NUMS[["a"]], CATS], axis=1)
    model = fit(X, tmp_path, model="tab_transformer", model_params={})
    flat = model.model_.embedding.num_flat_embedding
    assert isinstance(flat.num_embedding, PiecewiseLinearEmbedding)


@pytest.mark.parametrize(
    "settings", [{"cat_encoding": "onehot"}, {"numeric_missing": "indicator"}])
def test_tab_transformer_embeds_the_numbers_among_other_inputs(tmp_path, settings):
    X = pd.concat([NUMS[["a"]].where(NUMS["a"] < 1), CATS], axis=1)
    model = fit(X, tmp_path, model="tab_transformer", model_params={}, **settings)
    flat = model.model_.embedding.num_flat_embedding
    assert len(flat.num_embedding.bins) == 1 and flat.n_bypass == flat.n_num - 1 > 0


def test_routing_some_columns_to_the_embedding(tmp_path):
    X = pd.concat([NUMS[["a"]].assign(b=NUMS["a"] ** 3), CATS], axis=1)
    model = fit(X, tmp_path, model="ft_transformer", num_embedding_cols=["b"],
                model_params={"d_block": 16, "n_blocks": 1})
    assert len(model.model_.embedding.num_tokens.bins) == 1


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 48, 49])
def test_a_table_with_few_rows_gets_fewer_bins(rows):
    X = pd.DataFrame({"a": RNG.normal(size=rows), "same": np.full(rows, 3.0)})
    model = MasaRegressor(model="realmlp", model_params={"hidden_sizes": [8]}, n_epochs=1,
                          num_embedding="ple", numeric_scaler="none", device="cpu").fit(X, X["a"])
    edges, constant = (bins.numpy() for bins in model.model_.embedding.num_embedding.bins)
    assert len(constant) == 2 and len(edges) == max(1, min(48, rows - 1)) + 1
    if rows > 1:
        np.testing.assert_allclose(edges[[0, -1]], [X["a"].min(), X["a"].max()], rtol=1e-6)
    assert np.isfinite(model.predict(X)).all()


def test_too_few_bins_are_still_an_error():
    with pytest.raises(ValueError, match="n_bins must be > 1"):
        fit(NUMS, None, model_params={"n_bins": 1})
