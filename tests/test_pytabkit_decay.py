import numpy as np
import pytest
import torch

from masamlp.core.ensemble import _name_factors
from masamlp.core.trainer import _build_param_groups, _make_optimizer, flat_cos
from masamlp.models import build_model
from test_frozen_default_predictions import prediction


def test_nonbinary_weight_factor_is_squared_too():
    class Factored(torch.nn.Module):
        pytabkit_decay = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

        def param_groups(self):
            return [{"params": [self.weight], "lr_factor": .5, "wd_factor": .25}]

    model = Factored()
    groups = _build_param_groups(model, [], .125, .125)
    opt = _make_optimizer("adamw", groups, .125, .125, None)
    model.weight.grad = torch.zeros_like(model.weight)
    opt.step()
    expected = torch.full_like(model.weight, 1 - .125**2 * .5**2 * .25**2)
    assert torch.equal(model.weight, expected)


@pytest.mark.parametrize("name", ["realm", "realmlp"])
def test_pytabkit_squared_factors_and_scheduled_decay(name):
    model = build_model(name, dict(hidden_sizes=[8], pytabkit_decay=True,
                                  scale_lr_factor=6., plr_lr_factor=.1,
                                  first_layer_lr_factor=.3, num_scaling=True), 2, [], 1, "pbld")
    base = {id(p): (g.get("lr_factor", 1.), g.get("wd_factor", 1.))
            for g in model.param_groups() for p in g["params"]}
    groups = _build_param_groups(model, [], .01, .02)
    opt = _make_optimizer("adamw", groups, .01, .02, None)
    for t in [0., .8]:
        before = {id(p): p.detach().clone() for p in model.parameters()}
        for group in groups:
            group["weight_decay"] = .02 * flat_cos(t) * group["wd_factor"]
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        opt.step()
        for p in model.parameters():
            lf, wf = base[id(p)]
            expected = before[id(p)] * (1 - .01 * .02 * flat_cos(t) * lf**2 * wf**2)
            torch.testing.assert_close(p, expected, atol=0, rtol=0)
    for n, p in model.named_parameters():
        lf, wf = base[id(p)]
        assert _name_factors(model)[n] == (lf, wf**2 * lf)
    with pytest.raises(ValueError, match="pytabkit_decay"):
        _make_optimizer("adam", groups, .01, .02, None, "coupled")


@pytest.mark.parametrize("name", ["realm", "realmlp"])
def test_squared_decay_flag_off_is_legacy(name):
    np.testing.assert_array_equal(prediction(name), prediction(name,
                                  {"model_params": {"pytabkit_decay": False}}))
