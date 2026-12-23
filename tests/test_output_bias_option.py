import numpy as np
import pytest
import torch

from masamlp import MasaClassifier
from masamlp.models.realm import RealMNet
from masamlp.models.realmlp import RealMLPNet
from test_frozen_default_predictions import prediction


@pytest.mark.parametrize("name,cls", [("realm", RealMNet), ("realmlp", RealMLPNet)])
def test_preserve_he5_bias_through_estimator(monkeypatch, tmp_path, name, cls):
    original = cls.data_init
    heads = []

    def capture(model, *args):
        original(model, *args)
        heads.append(model.output_layer.bias.detach().clone())

    monkeypatch.setattr(cls, "data_init", capture)
    x = np.random.default_rng(11).normal(size=(24, 2))
    params = dict(hidden_sizes=[8, 8], init_mode="std+he5", zero_init_output=False,
                  preserve_output_bias_init=True)
    model = MasaClassifier(model=name, model_params=params, n_epochs=0,
                           device="cpu", amp=False).fit(x, np.arange(24) % 2)
    assert torch.equal(model.model_.output_layer.bias, heads[-1])
    model.save_model(tmp_path / "m")
    restored = MasaClassifier.load_model(tmp_path / "m")
    np.testing.assert_array_equal(model.predict_proba(x), restored.predict_proba(x))


@pytest.mark.parametrize("name", ["realm", "realmlp"])
def test_bias_flag_off_is_legacy(name):
    np.testing.assert_array_equal(prediction(name),
        prediction(name, {"model_params": {"preserve_output_bias_init": False}}))
