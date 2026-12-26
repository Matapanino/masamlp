"""estimate_cols: per-row weighted averages of columns that estimate one quantity."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from masamlp import MasaClassifier, MasaRegressor
from masamlp.data.preprocessing import TabularPreprocessor
from masamlp.models.base import FeatureEmbedding

EST = ["fine", "coarse"]


def _frame(n=600, seed=0):
    """Two noisy estimates of one signal; ``support`` says which one to trust."""
    rng = np.random.default_rng(seed)
    signal, support = rng.normal(size=n), rng.uniform(-1, 1, n)
    df = pd.DataFrame({
        "other": rng.normal(50, 9, n),
        "fine": signal + rng.normal(size=n) * np.where(support > 0, 0.1, 4.0),
        "support": support,
        "coarse": signal + rng.normal(size=n) * np.where(support > 0, 4.0, 0.1),
        "kind": rng.choice(["a", "b", "c"], n),
    })
    return df, (signal > 0).astype(int)


_KW = dict(model_params={"hidden_sizes": [16]}, n_epochs=2, batch_size=64, device="cpu",
           n_threads=1, learning_rate=0.01)


@pytest.mark.parametrize("scaler", ["quantile", "midrank", "standard", "robust", "rssc", "none"])
def test_estimates_share_one_scale_and_other_columns_keep_theirs(scaler):
    df, _ = _frame()
    df.loc[3, "fine"] = np.nan
    x = TabularPreprocessor(scaler).fit_transform(df)[0]
    pre = TabularPreprocessor(scaler, common_scale_cols=EST).fit(df)
    z = pre.transform(df)[0]
    np.testing.assert_array_equal(z[:, [0, 2]], x[:, [0, 2]])
    raw = df[EST].fillna(df[EST].median()).to_numpy()
    np.testing.assert_allclose(z[:, [1, 3]], (raw - raw.mean()) / raw.std(), rtol=1e-4, atol=1e-5)
    again = TabularPreprocessor.from_state(*pre.get_state())
    np.testing.assert_array_equal(again.transform(df)[0], z)


def test_tiny_estimates_do_not_divide_by_zero():
    df, _ = _frame()
    df[EST] *= 1e-170
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = TabularPreprocessor("standard", common_scale_cols=EST).fit_transform(df)[0]
    assert np.isfinite(z).all()


@pytest.mark.parametrize("extra", [{}, {"num_embedding": "pbld"},
                                   {"num_embedding": "plr", "num_embedding_idx": [0]}])
def test_mixtures_are_convex_and_leave_the_other_outputs_alone(extra):
    kw = dict(n_num=4, cat_cardinalities=[4], num_scaling=True, **extra)
    torch.manual_seed(0)
    plain = FeatureEmbedding(**kw)
    torch.manual_seed(0)
    mixed = FeatureEmbedding(**kw, estimate_idx=[1, 3], reliability_idx=[2], n_mixtures=3)
    x, c = torch.randn(50, 4), torch.randint(0, 4, (50, 1))
    torch.nn.init.normal_(mixed.mixer.conditioner[-1].weight)  # far from equal weights
    out = mixed(x, c)
    assert mixed.d_out == plain.d_out + 3 == out.shape[1]
    assert mixed.feature_chunk_sizes == [*plain.feature_chunk_sizes, 3]
    assert torch.equal(out[:, :-3], plain(x, c))
    low, high = x[:, [1, 3]].min(dim=1).values, x[:, [1, 3]].max(dim=1).values
    assert ((out[:, -3:] >= low[:, None] - 1e-6) & (out[:, -3:] <= high[:, None] + 1e-6)).all()
    assert out[:, -3:].std(dim=1).max() > 0.01
    # Only the estimates and their reliabilities reach the weights.
    moved = x.clone()
    moved[:, 0] += 5
    assert torch.equal(mixed(moved, c)[:, -3:], out[:, -3:])
    covered = sorted(i for group in mixed.adapter_feature_groups() for i in group)
    assert covered == list(range(mixed.d_out))


@pytest.mark.parametrize("model,params", [
    ("realmlp", {"hidden_sizes": [16]}), ("resnet", {"d": 8, "n_blocks": 1}),
    ("tabm", {"k": 2, "d": 8, "n_blocks": 1}), ("grn", {"d": 8, "n_blocks": 1}),
    ("modernnca", {"dim": 8}),
])
@pytest.mark.parametrize("embedding", [None, "ple"])
def test_every_flat_model_accepts_them(tmp_path, model, params, embedding):
    df, y = _frame(200)
    est = MasaClassifier(**{**_KW, "model": model, "model_params": params},
                         num_embedding=embedding, estimate_cols=EST, reliability_cols=["support"])
    est.fit(df, y)
    assert est.model_.embedding.mixer is not None
    est.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(df), est.predict_proba(df))


def test_the_gate_learns_which_estimate_to_trust():
    df, y = _frame(3000)
    new, y_new = _frame(3000, seed=1)
    # One linear readout: without mixtures it cannot switch between the columns.
    kw = {**_KW, "model": "realmlp", "model_params": {"hidden_sizes": []}, "n_epochs": 20,
          "learning_rate": 0.02}
    plain = MasaClassifier(**kw).fit(df, y)
    mixed = MasaClassifier(**kw, estimate_cols=EST, reliability_cols=["support"]).fit(df, y)
    score = [roc_auc_score(y_new, m.predict_proba(new)[:, 1]) for m in (plain, mixed)]
    assert score[1] > 0.95 > score[0] + 0.05


def test_vectorized_members_match_the_api():
    df, y = _frame(200)
    est = MasaRegressor(**_KW, model="realmlp", n_ens=3, ens_mode="vectorized",
                        estimate_cols=EST).fit(df, y.astype(float))
    assert est.predict(df).shape == (200,)


@pytest.mark.parametrize("kw,match", [
    (dict(estimate_cols=["fine"]), "at least two"),
    (dict(estimate_cols=["fine", "kind"]), "categorical"),
    (dict(estimate_cols=EST, reliability_cols=["fine"]), "both"),
    (dict(reliability_cols=["support"]), "estimate_cols"),
    (dict(estimate_cols=EST, model="ft_transformer", model_params={}), "ft_transformer"),
    (dict(estimate_cols=EST, model="gpt", model_params={}), "gpt"),
])
def test_wrong_settings_are_explained(kw, match):
    df, y = _frame(100)
    with pytest.raises(ValueError, match=match):
        MasaClassifier(**{**_KW, "model": "realmlp", **kw}).fit(df, y)


def test_positions_and_names_mean_the_same_columns():
    df, y = _frame(200)
    x = df.drop(columns="kind").to_numpy()
    kw = {**_KW, "model": "realmlp"}
    named = MasaClassifier(**kw, estimate_cols=["1", "3"], reliability_cols=["2"]).fit(x, y)
    for cols in ([1, 3], np.array([1, 3])):
        est = MasaClassifier(**kw, estimate_cols=cols, reliability_cols=[2]).fit(x, y)
        np.testing.assert_array_equal(est.predict_proba(x), named.predict_proba(x))


@pytest.mark.parametrize("scaler", ["quantile", "rssc"])
def test_a_corrupt_estimate_does_not_break_the_prediction(scaler):
    df, y = _frame(200)
    est = MasaClassifier(**_KW, model="realmlp", numeric_scaler=scaler, estimate_cols=EST)
    est.fit(df, y)
    for value in (1e39, -1e300):
        assert np.isfinite(est.predict_proba(df.assign(fine=value))).all()


@pytest.mark.parametrize("value", [0.1, 0.3, 1.0])
def test_constant_columns_are_not_divided_by_a_rounding_error(value):
    df = pd.DataFrame({"a": np.full(97, value), "b": np.full(97, value)})
    moved = df + 0.01
    for options, later in (({"common_scale_cols": ["a", "b"]}, 0.01),  # their scale is 1
                           ({"numeric_scaler": "standard"}, 0.0)):  # they stay 0
        pre = TabularPreprocessor(**options).fit(df)
        np.testing.assert_allclose(pre.transform(df)[0], 0, atol=1e-6)
        np.testing.assert_allclose(pre.transform(moved)[0], later, atol=1e-6)


@pytest.mark.parametrize("params", [{"n_mixtures": 0}, {"n_mixtures": -1}, {"mixture_hidden": 0}])
def test_mixture_sizes_must_be_positive(params):
    df, y = _frame(100)
    with pytest.raises(ValueError, match="n_mixtures and mixture_hidden"):
        MasaClassifier(**{**_KW, "model_params": {"hidden_sizes": [8], **params}},
                       model="realmlp", estimate_cols=EST).fit(df, y)
