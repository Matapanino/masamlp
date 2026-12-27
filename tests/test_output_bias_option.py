import numpy as np
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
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


def _tabm(cls, y, variant, n_epochs=0, **params):
    x = np.random.default_rng(3).normal(size=(len(y), 2))
    model = cls(model="tabm", model_params=dict(variant=variant, k=3, d=8, n_blocks=1, **params),
                n_epochs=n_epochs, device="cpu", random_state=0,
                **({"objective": "poisson"} if cls is MasaRegressor else {})).fit(x, y)
    return model, x


@pytest.mark.parametrize("cls,y,prior", [
    (MasaRegressor, np.arange(60) + 9970.5, np.log(10000)),
    (MasaClassifier, np.arange(60) % 4 == 0, np.log(1 / 3)),
])
def test_full_tabm_can_start_at_the_prior_like_mini(cls, y, prior):
    own, x = _tabm(cls, y, "full")
    asked, _ = _tabm(cls, y, "full", preserve_output_bias_init=False)
    mini, _ = _tabm(cls, y, "mini")
    for model in (asked, mini):
        bias = model.model_.output_layer.bias
        torch.testing.assert_close(bias, torch.full_like(bias, prior))
    # Without the option the heads keep their own independent biases.
    assert own.model_.output_layer.bias.abs().max() <= 8 ** -0.5
    assert own.model_.output_layer.bias.unique().numel() == 3
    for name, value in own.model_.state_dict().items():
        if name != "output_layer.bias":
            assert torch.equal(value, asked.model_.state_dict()[name]), name


@pytest.mark.parametrize("variant,default", [("full", True), ("mini", False)])
def test_the_tabm_default_of_the_option(variant, default):
    y = np.arange(60) % 2
    model, x = _tabm(MasaClassifier, y, variant, n_epochs=2)
    named, _ = _tabm(MasaClassifier, y, variant, n_epochs=2, preserve_output_bias_init=default)
    np.testing.assert_array_equal(model.predict_proba(x), named.predict_proba(x))
