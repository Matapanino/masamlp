"""Train-only statistics, flag composition, and persisted configuration contracts."""
import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.presets import modernnca_params

RECIPES = {
    "realm": dict(num_embedding="pbld", num_embedding_cols=["a", "b"],
                  binary_two_logits=True, cat_encoding="hybrid", onehot_max_categories=2,
                  model_params=dict(k=2, hidden_sizes=[8, 8], init_mode="std+he5",
                                    zero_init_output=False, preserve_output_bias_init=True,
                                    pytabkit_decay=True, unknown_category_zero=True)),
    "ft_transformer": dict(model_params=dict(d_block=8, n_blocks=2, attention_n_heads=1,
        categorical_bias=True, official_attention=True, official_weight_decay=True,
        unknown_category_zero=True)),
    "tabm": dict(cat_encoding="hybrid", onehot_max_categories=2,
                 model_params=dict(d=8, k=2, n_blocks=2, official_adapter_init=True,
                                   official_weight_decay=True, unknown_category_zero=True)),
    "modernnca": modernnca_params(),
}


@pytest.mark.parametrize("name", RECIPES)
def test_validation_cannot_change_fit_state_without_selection_and_roundtrip(name, tmp_path):
    rng = np.random.default_rng(29)
    x = pd.DataFrame(rng.normal(size=(24, 2)), columns=["a", "b"])
    x["small"] = ["u", "v"] * 12
    x["large"] = ["a", "b", "c", "d"] * 6
    y = np.arange(24) % 2
    valid = x.iloc[:8].copy()
    other = valid.iloc[:5].copy()
    other[["a", "b"]] += 1000
    other["large"] = "validation-only"
    kw = dict(model=name, n_epochs=2, batch_size=12, numeric_scaler="standard",
              device="cpu", amp=False, n_threads=1, random_state=91, weight_decay=.01)
    kw.update(RECIPES[name])
    first = MasaClassifier(**kw).fit(x, y, eval_set=[(valid, y[:8])])
    second = MasaClassifier(**kw).fit(x, y, eval_set=[(other, 1-y[:5])])
    assert first.best_iteration_ is None and second.best_iteration_ is None
    for key, value in first.model_.state_dict().items():
        assert torch.equal(value, second.model_.state_dict()[key]), key
    assert first.preprocessor_.get_state()[0] == second.preprocessor_.get_state()[0]
    for key, value in first.preprocessor_.get_state()[1].items():
        np.testing.assert_array_equal(value, second.preprocessor_.get_state()[1][key])
    if name == "tabm":
        assert first.model_.embedding.num_input_chunks == [1, 1, 1]
    if name == "modernnca":
        assert first.model_.cand_y.shape[0] == len(x)
        assert torch.equal(first.model_.cand_y, torch.tensor(y))
    first.save_model(tmp_path / name)
    loaded = MasaClassifier.load_model(tmp_path / name)
    np.testing.assert_allclose(first.predict_proba(other), loaded.predict_proba(other),
                               atol=1e-6, rtol=0)


@pytest.mark.parametrize("mode", ["loop", "vectorized"])
def test_pytabkit_decay_runs_in_both_ensemble_modes(mode):
    x = np.random.default_rng(3).normal(size=(24, 2))
    m = MasaClassifier(model="realmlp", model_params=dict(hidden_sizes=[8],
        pytabkit_decay=True), n_epochs=2, n_ens=2, ens_mode=mode, weight_decay=.02,
        weight_decay_schedule="flat_cos", device="cpu", amp=False, n_threads=1)
    assert np.isfinite(m.fit(x, np.arange(24) % 2).predict_proba(x)).all()
