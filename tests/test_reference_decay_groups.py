import numpy as np
import pytest
import torch

from masamlp.core.ensemble import _name_factors
from masamlp.core.trainer import _build_param_groups, _make_optimizer
from masamlp.models import build_model
from test_frozen_default_predictions import prediction


def test_tabm_ple_groups_match_linear_embedding_exemption():
    model = build_model("tabm", dict(k=2, d=8, n_blocks=1, official_weight_decay=True,
        _ple_bins=[[0., 1., 2.], [-1., 1.]]), 2, [], 1, "ple")
    groups = _build_param_groups(model, [], .01, .1)
    factors = {id(p): g["wd_factor"] for g in groups for p in g["params"]}
    ple = model.embedding.num_embedding
    assert factors[id(ple.linear.weight)] == 0
    assert factors[id(ple.linear.bias)] == 0
    assert factors[id(ple.ple_weight)] == 1


@pytest.mark.parametrize("name", ["tabm", "ft_transformer"])
def test_official_groups_cover_every_parameter_once_and_control_decay(name):
    params = ({"k": 2, "d": 8, "n_blocks": 2} if name == "tabm" else
              {"d_block": 8, "n_blocks": 2, "attention_n_heads": 2})
    model = build_model(name, {**params, "official_weight_decay": True}, 2, [4], 1,
                        num_embedding="plr")
    groups = _build_param_groups(model, [], .01, .1)
    by_id = {id(p): g["wd_factor"] for g in groups for p in g["params"]}
    assert len(by_id) == sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    expected_zero = set()
    for key, p in model.named_parameters():
        if name == "ft_transformer":
            # rtdl e3ed46ca make_parameter_groups excludes BLOCK norms, not head norm.
            exempt = (key.startswith("embedding.") or key == "cls_token" or
                      key.endswith("bias") or (key.startswith("blocks.") and
                      ("attention_norm." in key or "ffn_norm." in key)))
        else:
            # TabM b53fd7cf paper/lib/deep.py: periodic frequencies and bias;
            # learned category embeddings and PLR projection weights still decay.
            exempt = key.endswith("bias") or key.endswith("frequencies")
        assert by_id[id(p)] == (0. if exempt else 1.), key
        if exempt:
            expected_zero.add(key)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = _make_optimizer("adamw", groups, .01, .1, None)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for key, p in model.named_parameters():
        expected = before[key] if key in expected_zero else before[key] * (1 - .01 * .1)
        torch.testing.assert_close(p, expected, atol=0, rtol=0)
    assert {n: factors[1] for n, factors in _name_factors(model).items()} == {
        n: by_id[id(p)] for n, p in model.named_parameters()}


@pytest.mark.parametrize("name", ["tabm", "ft_transformer"])
def test_decay_flag_off_is_legacy(name):
    np.testing.assert_array_equal(prediction(name), prediction(name,
                                  {"model_params": {"official_weight_decay": False}}))
