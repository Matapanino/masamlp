"""``linear_skip_cols`` on the models that keep ``k`` members (TabM, RealM)."""

import numpy as np
import pandas as pd
import pytest
import torch

from masamlp import MasaClassifier, MasaRegressor
from masamlp.core.trainer import _build_param_groups
from masamlp.models import build_model

RNG = np.random.default_rng(0)
FRAME = pd.DataFrame(RNG.normal(size=(200, 3)), columns=["a", "b", "score"])
FRAME["c"] = RNG.choice(list("xyz"), 200)
TARGET = 2.0 * FRAME["score"] + 0.1 * FRAME["a"]
MODELS = {
    "tabm-mini": ("tabm", {"variant": "mini", "k": 3, "d": 8}),
    "tabm-full": ("tabm", {"variant": "full", "k": 3, "d": 8}),
    "realm": ("realm", {"hidden_sizes": [8], "k": 3}),
}


@pytest.fixture(params=MODELS)
def model(request):
    return MODELS[request.param]


def build(name, params, seed=0):
    torch.manual_seed(seed)
    return build_model(name, params, n_num=3, cat_cardinalities=[4], out_dim=2).eval()


def test_starts_as_the_same_model_and_adds_a_linear_map(model):
    name, params = model
    x_num, x_cat = torch.randn(6, 3), torch.randint(0, 4, (6, 1))
    plain, skip = build(name, params), build(name, {**params, "linear_skip_idx": [2]})
    before = plain(x_num, x_cat)
    torch.testing.assert_close(skip(x_num, x_cat), before, rtol=0, atol=0)
    with torch.no_grad():
        skip.linear_skip.weight.copy_(torch.tensor([[1.5, -2.0]]))
        skip.linear_skip.bias.copy_(torch.tensor([0.25, 0.0]))
    expected = before + (x_num[:, 2:] @ torch.tensor([[1.5, -2.0]])
                         + torch.tensor([0.25, 0.0]))[:, None]
    torch.testing.assert_close(skip(x_num, x_cat), expected)
    members = skip(x_num[:, None].expand(-1, 3, -1), x_cat[:, None].expand(-1, 3, -1))
    torch.testing.assert_close(members, expected)


def test_has_its_own_learning_rate_and_no_weight_decay(model):
    name, params = model
    net = build(name, {**params, "linear_skip_idx": [0, 2], "linear_skip_lr_factor": 5.0})
    groups = _build_param_groups(net, [], lr=0.01, weight_decay=0.1)
    own = [g for g in groups if any(p is net.linear_skip.weight for p in g["params"])]
    assert len(own) == 1 and len(own[0]["params"]) == 2
    assert own[0]["lr"] == pytest.approx(0.05) and own[0]["weight_decay"] == 0.0
    listed = [id(p) for g in groups for p in g["params"]]
    assert sorted(listed) == sorted(id(p) for p in net.parameters())


@pytest.mark.parametrize("settings", [{}, {"share_training_batches": False},
                                      {"n_ens": 2, "ens_mode": "vectorized"}])
def test_fit_save_and_load(tmp_path, model, settings):
    name, params = model
    if name == "realm" and "ens_mode" in settings:
        pytest.skip("realm trains outer ensembles in loop mode only")
    est = MasaRegressor(model=name, model_params=params, linear_skip_cols=["score"],
                        linear_skip_lr_factor=3.0, n_epochs=3, device="cpu", random_state=0,
                        **settings).fit(FRAME, TARGET)
    assert est.models_[0].linear_skip.weight.abs().max() > 0
    est.save_model(str(tmp_path / "m"))
    loaded = MasaRegressor.load_model(str(tmp_path / "m"))
    np.testing.assert_array_equal(loaded.predict(FRAME), est.predict(FRAME))


def test_other_models_name_the_ones_that_support_it():
    with pytest.raises(ValueError, match="realmlp.*realm.*tabm"):
        MasaClassifier(model="resnet", linear_skip_cols=["score"], n_epochs=1,
                       device="cpu").fit(FRAME, TARGET > 0)
