"""A category column with only missing values has no one-hot inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import TINY_PARAMS, TRAIN_KWARGS
from masamlp import MasaClassifier

RNG = np.random.default_rng(0)
X = pd.DataFrame({"a": RNG.normal(size=60), "gone": pd.Series([None] * 60, dtype=object),
                  "k": RNG.choice(list("xyz"), 60), "b": RNG.normal(size=60)})
Y = (X["a"] > 0).astype(int)
SETTINGS = [(name, params, TRAIN_KWARGS.get(name, {})) for name, params in TINY_PARAMS.items()] + [
    ("tabm", {"k": 2, "d": 8, "variant": "full"}, {}),
    ("tabm", {"k": 2, "d": 8, "variant": "full"}, {"num_embedding": "ple"}),
    ("tabm", {"k": 2, "d": 8, "official_adapter_init": True}, {}),
    ("cnn", {"channels": 4}, {}),
    ("gnn", {"neighbor_heads": 0}, {}),
    ("gpt", {"d_model": 8, "n_layers": 1, "n_heads": 1}, {}),
]


def fit(model, params, **settings):
    return MasaClassifier(model=model, model_params=params, n_epochs=1, device="cpu",
                          random_state=0, **settings).fit(X, Y)


@pytest.mark.parametrize("cat_encoding", ["onehot", "hybrid"])
@pytest.mark.parametrize("model,params,settings", SETTINGS)
def test_every_model_fits(tmp_path, model, params, settings, cat_encoding):
    fitted = fit(model, params, cat_encoding=cat_encoding, **settings)
    new = X.assign(gone="now there")
    want = fitted.predict_proba(new)
    assert np.isfinite(want).all()
    fitted.save_model(str(tmp_path / "m"))
    loaded = MasaClassifier.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict_proba(new), want)


@pytest.mark.parametrize("option", ["tower_groups", "first_layer_groups"])
def test_groups_may_name_it(option):
    groups = [["a", "gone"], ["k", "b"]]
    model = fit("realmlp", {"hidden_sizes": [8], option: groups}, cat_encoding="onehot")
    # The numeric block is a, b, then the three inputs of k.
    assert model.resolved_model_params_[option] == [[0], [2, 3, 4, 1]]
    alone = [["a", "b"], ["gone"], ["k"]]
    model = fit("realmlp", {"hidden_sizes": [8], option: alone}, cat_encoding="onehot")
    assert model.resolved_model_params_[option] == [[0, 1], [2, 3, 4]]
    with pytest.raises(ValueError, match="unknown columns.*nowhere"):
        fit("realmlp", {"hidden_sizes": [8], option: [["a", "nowhere"], ["k", "b"]]})
