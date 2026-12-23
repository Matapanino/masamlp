"""numeric_missing="indicator": tell the model which numbers were imputed."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from masamlp import MasaClassifier
from masamlp.data.preprocessing import TabularPreprocessor


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    df["k"] = rng.choice(["u", "v", "w"], n)
    df.loc[rng.random(n) < 0.3, "b"] = np.nan
    return df


@pytest.mark.parametrize("scaler", ["quantile", "midrank", "standard", "robust", "rssc", "none"])
@pytest.mark.parametrize("encoding", ["embedding", "onehot"])
def test_only_columns_missing_in_fit_get_an_indicator(scaler, encoding):
    df = _frame()
    plain = TabularPreprocessor(scaler, cat_encoding=encoding).fit(df)
    pre = TabularPreprocessor(scaler, cat_encoding=encoding, numeric_missing="indicator").fit(df)
    base, codes = plain.transform(df)
    x, codes2 = pre.transform(df)
    assert x.shape[1] == base.shape[1] + 1 == pre.transform_width()[0]
    assert sum(pre.numeric_chunk_sizes()) == x.shape[1]
    np.testing.assert_array_equal(x[:, :-1], base)  # existing columns keep their place
    np.testing.assert_array_equal(codes, codes2)
    flag = df["b"].isna().to_numpy()
    assert len(np.unique(x[flag, -1])) == len(np.unique(x[~flag, -1])) == 1
    assert x[flag, -1][0] > x[~flag, -1][0]

    new = _frame(20, seed=1)
    new.loc[0, "a"] = np.nan  # never missing in fit: imputed as before, no new column
    assert pre.transform(new)[0].shape == (20, x.shape[1])
    meta, arrays = pre.get_state()
    np.testing.assert_array_equal(
        TabularPreprocessor.from_state(meta, arrays).transform(new)[0], pre.transform(new)[0]
    )


def test_no_missing_values_means_no_change():
    df = _frame().fillna(0.0)
    a = TabularPreprocessor("standard").fit_transform(df)[0]
    b = TabularPreprocessor("standard", numeric_missing="indicator").fit_transform(df)[0]
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("embedding", [None, "plr", "ple"])
def test_the_model_learns_from_missingness(tmp_path, embedding):
    df = _frame(600)
    y = df["b"].isna().astype(int).to_numpy()
    kw = dict(model="grn", model_params={"d": 16, "n_blocks": 1}, num_embedding=embedding,
              n_epochs=15, batch_size=64, learning_rate=5e-3, device="cpu", n_threads=1)
    aware = MasaClassifier(**kw, numeric_missing="indicator").fit(df, y)
    assert roc_auc_score(y, aware.predict_proba(df)[:, 1]) > 0.99
    aware.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(df), aware.predict_proba(df))


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="numeric_missing"):
        MasaClassifier(numeric_missing="drop", device="cpu").fit(_frame(), np.arange(400) % 2)


def test_wide_onehot_inputs_warn(monkeypatch):
    n = 3000
    df = pd.DataFrame({"id": [f"u{i}" for i in range(n)], "x": np.arange(n, dtype=float)})
    kw = dict(model="grn", model_params={"d": 4, "n_blocks": 1}, n_epochs=0, device="cpu")
    y = np.arange(n) % 2

    def never(self, X):
        raise MemoryError

    # The advice has to come before the table that may not fit in memory.
    monkeypatch.setattr(TabularPreprocessor, "transform", never)
    for options, advice in [({"cat_encoding": "onehot"}, "cat_encoding='hybrid'"),
                            ({"cat_encoding": "hybrid", "onehot_max_categories": 4000},
                             "lower onehot_max_categories")]:
        with (pytest.warns(UserWarning, match=f"into 3000 inputs.*{advice}"),
              pytest.raises(MemoryError)):
            MasaClassifier(**kw, **options).fit(df, y)


def test_many_numbers_are_no_reason_to_warn():
    df = pd.DataFrame(np.zeros((40, 2100), dtype=np.float32)).add_prefix("x")
    df["flag"] = ["yes", "no"] * 20
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MasaClassifier(model="grn", model_params={"d": 4, "n_blocks": 1}, n_epochs=0,
                       device="cpu", cat_encoding="hybrid").fit(df, np.arange(40) % 2)
