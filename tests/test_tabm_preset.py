"""``tabm_params()`` is the default recipe of the reference implementation."""

import numpy as np
import pandas as pd
import pytest

from masamlp import MasaClassifier, MasaRegressor, tabm_params

RNG = np.random.default_rng(0)
FRAME = pd.DataFrame({"a": RNG.normal(size=120), "b": RNG.normal(size=120),
                      "c": RNG.choice(list("xyz"), 120), "flag": RNG.integers(0, 2, 120)})
TARGET = FRAME["a"] + (FRAME["c"] == "x")


def test_matches_the_reference_defaults():
    # yandex-research/tabm, README.md and example.ipynb (read 2026-12-23).
    params = tabm_params()
    assert (params["optimizer"], params["learning_rate"], params["weight_decay"]) == (
        "adamw", 2e-3, 3e-4)
    assert (params["batch_size"], params["grad_clip"]) == (256, 1.0)
    assert params["early_stopping_rounds"] == 16
    assert params["num_embedding"] == "ple"
    assert params["model_params"] == {
        "variant": "full", "k": 32, "d": 512, "dropout": 0.1, "n_bins": 48, "d_num_embedding": 16}
    params["model_params"]["k"] = 1
    assert tabm_params()["model_params"]["k"] == 32
    assert tabm_params(k=8)["model_params"]["k"] == 8


@pytest.mark.parametrize("columns", [["a", "b", "c", "flag"], ["a", "b"], ["c"]])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_fits_every_kind_of_table(columns, task):
    X, y = FRAME[columns], TARGET if task == "regression" else (TARGET > 0).astype(int)
    params = tabm_params(k=4)
    params["model_params"]["d"] = 16
    cls = MasaRegressor if task == "regression" else MasaClassifier
    model = cls(**{**params, "n_epochs": 3}, device="cpu", random_state=0)
    model.fit(X[:90], y[:90], eval_set=[(X[90:], y[90:])])
    assert np.isfinite(model.predict(X[90:])).all()
